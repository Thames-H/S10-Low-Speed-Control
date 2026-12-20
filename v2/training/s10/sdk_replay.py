"""End-to-end offline replay of the pinned SDK's stand and policy headers.

This additional test starts seated in the SDK MJCF and retains the complete
orientation and motor coordinate conversions. A deterministic memory fixture
takes the place of messaging, clocks and all hardware. The earlier flat
experiment starts from a common standing pose to isolate the policies.
"""
import argparse,ctypes as ct,hashlib,json,math,os
from pathlib import Path
import numpy as np
import mujoco as mj
import baseline as b

DIRECTION=np.array([1,1,-1,1,1,-1,1,-1,-1,1,-1,1,-1,-1,1,-1],dtype='f')
OFFSET=np.deg2rad(np.array([-35,-145,156,0,35,-145,156,0,-35,145,-156,0,35,145,-156,0]))
SEATED=np.array([-.438,-1.16,2.76,0,.438,-1.16,2.76,0,
                 -.438,1.16,-2.76,0,.438,1.16,-2.76,0],dtype='f')
lib=ct.CDLL(str(b.ROOT/'build/replay.so'))
lib.replay_error.restype=ct.c_char_p
lib.replay_start.argtypes=[ct.c_char_p]
lib.replay_start.restype=ct.c_void_p
lib.replay_tick.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_double,ct.c_void_p]
lib.replay_tick.restype=ct.c_int
lib.replay_close.argtypes=[ct.c_void_p]
lib.replay_close.restype=None

def publish(d,scales):
    packet=np.empty(41,'f')
    packet[:16]=(d.qpos[7:23]-OFFSET)*DIRECTION
    packet[16:32]=d.qvel[6:22]*DIRECTION
    w,x,y,z=d.sensordata[:4]
    euler=np.array([math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                    math.asin(max(-1.,min(1.,2.*(w*y-x*z)))),
                    math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))],dtype='f')
    packet[32:35]=euler.astype(float)*(180./math.pi)
    packet[35:38]=d.sensordata[7:10]
    packet[38:41]=scales
    return packet

def tick(handle,packet,rl,stamp):
    out=np.empty((5,16),'f')
    if packet.dtype!=np.float32 or packet.size!=41 or not packet.flags.c_contiguous:raise ValueError('Bad state')
    if lib.replay_tick(handle,packet.ctypes.data,int(rl),float(stamp),out.ctypes.data):
        raise RuntimeError(lib.replay_error().decode())
    out[1]=out[1]*DIRECTION+OFFSET
    out[3]*=DIRECTION
    return out

def step(m,d,out,n,forces=None):
    kp,qdes,kd,vdes,ff=out
    q,dq=d.qpos[7:23],d.qvel[6:22]
    for j in range(n):
        d.ctrl[:]=kp*(qdes-q)+kd*(vdes-dq)+ff
        mj.mj_step(m,d)
        if forces is not None:forces[j]=d.qfrc_actuator[6:22]

def warmup(m,handle,hold,init,idle,delay):
    d=mj.MjData(m)
    d.qpos[:3]=[0.,-2.5,.2] if init=='seated' else [0.,-2.5,.43]
    d.qpos[3:7]=[1.,0.,0.,0.]
    d.qpos[7:23]=SEATED if init=='seated' else b.DEFAULT
    mj.mj_forward(m,d)
    zero=np.zeros(3,'f')
    prev=np.zeros((5,16),'f')
    warm=[]
    if init=='seated':
        for _ in range(round(idle/.001)):mj.mj_step(m,d)
        for k in range(801):
            prev=tick(handle,publish(d,zero),False,k*.005)
            step(m,d,prev,5)
            if k%4==0:warm.append(b.pose(d.qpos))
        if d.qpos[2]<.3 or b.pose(d.qpos)[4]>.3:raise RuntimeError('Failed stand '+str(warm[-1]))
    after_stand=b.pose(d.qpos)
    for _ in range(hold*50):
        action=tick(handle,publish(d,zero),True,d.time)
        if delay:step(m,d,prev,delay)
        step(m,d,action,20-delay)
        warm.append(b.pose(d.qpos))
        prev=action
    return d,prev,warm,after_stand

def seated_starts(hold=5,idle=.5,delay=0):
    """Warm up with the pinned headers and clone a development start.

    Used only to screen checkpoint batches after gain ramp-up. Initial
    history is reconstructed from the SDK's final motor packet. Always use
    simulate() for the end-to-end SDK comparison on the exported model.
    """
    from .batch import Starts,Domain
    if hold<4 or not 0<=delay<20:raise ValueError('Need full gains and a valid delay')
    model=b.load_model()
    handle=lib.replay_start(os.fsencode(b.POLICY))
    if not handle:raise RuntimeError(lib.replay_error().decode())
    try:
        d,old,_,_=warmup(model,handle,hold,'seated',idle,delay)
    finally:lib.replay_close(handle)
    goal=old[1].copy()
    goal[3::4]=old[3,3::4]
    prev=((goal-b.DEFAULT)/b.SCALE)[b.TO_POLICY]
    dom=Domain(latency=delay)
    init=Starts.__new__(Starts)
    init.domains=[dom]
    init.m=[model];init.starts=[d];init.decimation=20
    init.obs=b.observation(d,np.zeros(3,'f'),prev)
    init.configs=dom.config()[None]
    return init

def series(m,handle,inputs,hold,init,idle,delay,schedule=None):
    """Replay normalized SDK input packets with optional timing perturbations.

    The 20 ms control periods always advance in full. Each row of the
    schedule gives an integer delay in ms and an event. Event 1 skips the
    policy tick and continues the previous PD target, event 2 uses the last
    physical measurement with the current command. Neither rewinds history.
    """
    inputs=np.asarray(inputs,dtype='f')
    if (inputs.ndim!=2 or inputs.shape[1]!=3 or not len(inputs) or
            not np.isfinite(inputs).all() or np.abs(inputs).max()>1 or not 0<=delay<20):
        raise ValueError('Expected one normalized three-component input per tick and delay below 20 ms')
    ns=len(inputs)
    if schedule is None:
        schedule=np.tile([delay,0],(ns,1))
    schedule=np.asarray(schedule)
    if (schedule.shape!=(ns,2) or not np.issubdtype(schedule.dtype,np.integer)
            or (schedule<0).any() or (schedule[:,0]>=20).any() or (schedule[:,1]>2).any()
            or schedule[0,1]==2):
        raise ValueError('Invalid latency or measurement event schedule')
    d,prev,warm,after_stand=warmup(m,handle,hold,init,idle,delay)
    forces=np.empty((ns,20,16))
    poses=np.empty((ns+1,5))
    commands=np.empty((ns,5,16),dtype='f')
    speeds=np.empty((ns+1,16),dtype='f')
    last=None
    for k in range(ns):
        wait,event=map(int,schedule[k])
        packet=publish(d,inputs[k])
        if event==1:
            action=prev
        else:
            observed=packet
            if event==2:
                observed=packet.copy()
                observed[:38]=last[:38]
            action=tick(handle,observed,True,d.time)
        last=packet
        poses[k]=b.pose(d.qpos)
        speeds[k]=d.qvel[6:22]
        commands[k]=action
        capture=forces[k]
        if wait:
            step(m,d,prev,wait,capture[:wait])
        step(m,d,action,20-wait,capture[wait:])
        prev=action
    poses[-1]=b.pose(d.qpos)
    speeds[-1]=d.qvel[6:22]
    if (not all(np.isfinite(x).all() for x in (poses,forces,speeds,commands))
            or d.warning.number.any()):
        raise RuntimeError('Invalid SDK trajectory')
    return np.asarray(warm),after_stand,poses,commands,forces,speeds

def simulate(m,handle,scales,seconds,hold,init,idle,delay):
    inputs=np.broadcast_to(scales,(seconds*50,3))
    warm,after_stand,poses,commands,forces,_=series(m,handle,inputs,hold,init,idle,delay)
    body,net=b.displacement(poses)
    rms=np.sqrt((forces**2).mean((0,1)))
    row=dict(input_scales=scales.tolist(),command=(b.DDS_GAIN*scales).tolist(),after_stand=list(after_stand),
             start=poses[0].tolist(),mean=(body.sum(0)/seconds).tolist(),net=net,
             steady=(body[100:].sum(0)/(seconds-2.)).tolist(),
             peak_tilt_deg=float(np.rad2deg(poses[:,4].max())),min_z=float(poses[:,2].min()),
             torque_rms=float(np.sqrt((rms**2).mean())),joint_rms=rms.tolist(),
             peak_torque=float(abs(forces).max()),warmup_sha256=hashlib.sha256(np.array(warm).tobytes()).hexdigest())
    return row,dict(warmup=np.asarray(warm),poses=poses,commands=commands,torque=forces)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--policy',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--seconds',default=10,type=int)
    ap.add_argument('--hold',default=5,type=int)
    ap.add_argument('--idle',default=.5,type=float)
    ap.add_argument('--delay-ms',default=0,type=int)
    ap.add_argument('--init',choices=['seated','standing'],default='seated')
    ap.add_argument('--scene',choices=['flat','track'],default='flat')
    ap.add_argument('--extended',action='store_true',help='also compare raw DDS values of 0.05 and idle')
    ap.add_argument('--axes',nargs='+',choices=('x','y','yaw'),default=['x','y','yaw'])
    ap.add_argument('--trace',action='store_true')
    args=ap.parse_args()
    if args.seconds<=2 or args.hold<0 or not 0<=args.delay_ms<20:ap.error('Bad timing')
    args.out.mkdir(exist_ok=True,parents=True)
    model=b.load_model(args.scene)
    meta=dict(policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),original_sha256=b.POLICY_SHA256,
              sdk_commit=b.REV,onnxruntime='1.22.0',init=args.init,scene=args.scene,idle=args.idle,
              stand_seconds=4.005 if args.init=='seated' else 0.,rl_hold=args.hold,seconds=args.seconds,
              delay_ms=args.delay_ms,joint_order=b.NAMES,stand_hz=200,policy_hz=50,physics_hz=1000)
    probes=[(tag,cmd/b.DDS_GAIN) for tag,cmd in b.cases(False) if tag in ['physical_'+a for a in args.axes]]
    if args.extended:probes+=[('dds_'+t,row) for t,row in zip(('x','y','yaw'),np.eye(3,dtype='f')*.05)]+[('idle',np.zeros(3,'f'))]
    records={}
    for label,scales in probes:
        pair={}
        for name,weights in [('official',b.POLICY),('candidate',args.policy)]:
            handle=lib.replay_start(os.fsencode(weights))
            if not handle:raise RuntimeError(lib.replay_error().decode())
            try:
                report,arrays=simulate(model,handle,scales,args.seconds,args.hold,args.init,args.idle,args.delay_ms)
            finally:lib.replay_close(handle)
            pair[name]=report
            if args.trace:np.savez_compressed(args.out/(label+'-'+name+'.npz'),**arrays)
            print(label,name,'mean',np.round(report['mean'],5),'tilt',round(report['peak_tilt_deg'],3),
                  'rms',round(report['torque_rms'],3),flush=True)
        pair['same_warmup']=pair['official']['warmup_sha256']==pair['candidate']['warmup_sha256']
        records[label]=pair
    (args.out/'summary.json').write_text(json.dumps(dict(meta=meta,cases=records),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
