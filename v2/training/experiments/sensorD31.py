"""Offline SDK sensitivity to calibration error on all three requested axes.

Angles and encoder zero points here are synthetic stresses, not measured
S10 tolerances. A constant encoder offset affects both reported position
and the drive's proportional feedback. It is present through the zero hold
and stand-up as well. No command component or previous action is edited.
"""
from pathlib import Path
import argparse,csv,io,json,os,hashlib,multiprocessing as mp,time
import numpy as np
import baseline as b
from s10 import sdk_replay as sdk
from . import seat270 as platform
from .sdkA88 import load as load_fast
P=Path('experiments')
V2={'sb75af':P/'stageb94/ai','sd00af':P/'staged19/ai'}
JOINTS=list(b.NAMES)
BASE=Path('sources/policy.onnx')
RAW=P/'stage302/extended'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def js(x):return (json.dumps(x,sort_keys=True,allow_nan=False,indent=1)+'\n').encode()
def emit(f,buf,verify):
    if verify:
        if f.read_bytes()!=buf:raise ValueError('report differs '+str(f))
    else:
        with f.open('xb')as out:out.write(buf)
def encode(rows):
    g=io.StringIO()
    w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows);return g.getvalue().encode()
def source(actor):
    return BASE if actor=='official' else Path('models')/(actor+'.onnx')
def calibration(a):
    cases=platform.scenarios(a.draws,a.seed)
    out=[]
    def add(label,scene='fixed4',joint=None,imu=(0.,0.,0.),noise=0.):
        key=len(out)
        if joint is None:joint=np.zeros(16)
        assert all(abs(joint[3::4])<1.e-9)
        out.append(dict(index=key,label=label,scene=scene,scenario=cases[scene],joint=joint.tolist(),
                  imu=list(imu),noise=noise,seed=a.seed+2707*key))
    for name in ['nominal','fixed4','fixed8']:add(name,name)
    for sign in (-1.,1.):
        key='neg'if sign<0 else'pos'
        add('roll_'+key,imu=(.35*sign,0.,0.))
        add('pitch_'+key,imu=(0.,.35*sign,0.))
        add('gyro_'+key,imu=(0.,0.,.004*sign))
        for code,slot in [('hip',0),('thigh',1),('knee',2)]:
            joint=np.zeros(16);joint[slot::4]=sign*.003*np.array([1.,-1.,1.,-1.])
            add(code+'_'+key,joint=joint)
    rng=np.random.default_rng(a.seed+37)
    for k in range(a.draws):
        joint=rng.normal(0.,.0024,16).clip(-.005,.005);joint[3::4]=0.
        imu=tuple((rng.uniform(-1.,1.,3)*[.31,.31,.004]).tolist())
        add('combined_%03d'%k,'mix_%03d'%k,joint,imu,1.)
    if a.smoke:out=[out[1],out[9],out[-1]]
    return out
def init(actor,runner):
    global policy,library,original_publish
    policy=source(actor)
    library=sdk.lib if actor=='official' or runner=='sdk' else load_fast(V2[actor],policy)
    original_publish=sdk.publish
class Calibration:
    def __init__(self,row):
        self.shift=np.array(row['joint'])
        self.offset=self.shift*sdk.DIRECTION
        self.euler=np.array(row['imu'][:2]);self.gyro=float(row['imu'][2])
        self.rng=np.random.default_rng(row['seed'])
        self.scale=row['noise']
        self.pristine=not (np.any(self.shift)or np.any(self.euler)or self.gyro or self.scale)
    def publish(self,d,v):
        packet=original_publish(d,v)
        if self.pristine:return packet
        packet[:16]+=self.offset
        packet[32:34]+=self.euler
        packet[37]+=self.gyro
        if self.scale:
            # Noise in the SDK readout is separate from the motor zero
            # offset used by the low-level position loop.
            e=self.rng.standard_normal(38)*self.scale
            packet[:16]+=.00044*e[:16]
            packet[16:32]+=.008*e[16:32]
            packet[32:35]+=.037*e[32:35]
            packet[35:38]+=.0013*e[35:38]
        if not np.array_equal(packet[38:41],v):raise ValueError("command changed")
        return packet
    def step(self,m,d,out,n,forces=None):
        kp,qdes,kd,vdes,ff=out
        q,dq=d.qpos[7:23],d.qvel[6:22]
        for j in range(n):
            d.ctrl[:]=kp*(qdes-(q+self.shift))+kd*(vdes-dq)+ff
            sdk.mj.mj_step(m,d)
            if forces is not None:forces[j]=d.qfrc_actuator[6:22]
def episode(actor,row,axis,seconds):
    cfg=row['scenario']
    dom=platform.Domain(**cfg['physics'])
    m=b.load_model(wheel_shape=dom.wheel_shape);dom.apply(m)
    raw,schedule=platform.packets(axis,cfg,seconds)
    shift=Calibration(row)
    original=sdk.lib,sdk.publish,sdk.step
    handle=library.replay_start(os.fsencode(policy))
    if not handle:raise RuntimeError(library.replay_error().decode())
    try:
        sdk.lib=library
        sdk.publish=shift.publish
        if shift.shift.any():sdk.step=shift.step
        warm,_,poses,ctrl,tau,speed=sdk.series(m,handle,raw,cfg['hold'],'seated',.5,cfg['delay'],schedule)
    finally:
        sdk.lib,sdk.publish,sdk.step=original
        library.replay_close(handle)
    trace=dict(raw=raw,schedule=schedule,warm=warm,pose=poses,speed=speed,square=(tau**2).mean(1),
               peak=np.abs(tau).max(1),target=ctrl[:,(1,3)])
    if row['index']<3:
        # Validate both engine and input against the separately recorded
        # SDK traces before accepting any calibration experiment.
        t='sd00af'if actor=='official'else actor
        role='official'if actor=='official'else'candidate'
        key='physical_'+('x','y','yaw')[axis]
        f=RAW/(t+'-60-'+str(cfg['delay']))/(key+'-'+role+'.npz')
        with np.load(f,allow_pickle=False)as x:
            for k,y in dict(poses=poses,commands=ctrl,torque=tau,warmup=warm).items():
                np.testing.assert_array_equal(y,x[k][:len(y)],err_msg=str(f)+' '+k)
        states=P/'staged27/capture'/(key+'-'+str(cfg['delay'])+'-'+actor+'.npz')
        with np.load(states,allow_pickle=False)as x:
            np.testing.assert_array_equal(speed,x['qvel'][:len(speed),6:22].astype('f'),err_msg=str(states))
    return trace
def summarize(row,axis,seconds,z):
    physical=platform.summary(axis,row['scenario'],seconds,z)
    p=z['pose']; v,_=b.displacement(p)
    s=np.r_[0.,v[:,axis].cumsum()]
    hz=50.
    def slow(n):return float((s[n:]-s[:-n]).min()*hz/n)
    ang=np.unwrap(p[:,3]);loc=(p[:,0]-p[0,0]+1j*(p[:,1]-p[0,1]))*np.exp(-1j*ang[0])
    dev=(abs(loc.imag),abs(loc.real),abs(loc))[axis]
    vel=v[:,axis]*hz
    rms=np.sqrt(z['square'].mean(0))
    assert rms.shape==(16,)
    return dict(case=row['label'],axis=('x','y','yaw')[axis],scene=row['scene'],delay=row['scenario']['delay'],
        success=int(physical['upright']and s[-1]>0 and physical['net_in_start_frame'][axis]>0),
        upright=int(physical['upright']),speed=float(vel.mean()),minimum1=slow(50),minimum200=slow(10),
        retreat=float(np.max(np.maximum.accumulate(s)-s)),sd=float(vel[100:].std()),
        offset=float(dev.max()),tilt=physical['max_tilt_deg'],height=physical['min_z'],
        dv=physical['leg_delta_rms'],rms=float(np.sqrt(np.mean(rms**2))),peak=float(z['peak'].max()),
        lost=physical['missed'],stale=physical['stale'],**dict(zip(JOINTS,rms.tolist())))
def one(job):
    a,row,axis=job
    f=a.out/(str(row['index'])+'-'+str(axis)+'.npz')
    if a.verify:
        with np.load(f,allow_pickle=False)as x:z={k:x[k]for k in x.files}
        if row['index'] in a.replay:
            fresh=episode(a.actor,row,axis,a.seconds)
            for k in z:np.testing.assert_array_equal(z[k],fresh[k])
    else:
        z=episode(a.actor,row,axis,a.seconds)
        with f.open('xb')as g:np.savez_compressed(g,**z)
    return dict(actor=a.actor,**summarize(row,axis,a.seconds,z),file=f.name,digest=sha(f))
def main(a):
    tic=time.monotonic()
    cases=calibration(a)
    if not a.verify:a.out.mkdir(parents=True)
    if a.actor=='official':assert sha(BASE)==b.POLICY_SHA256
    if a.actor!='official'and a.backend=='native':assert a.actor in V2
    runtime=Path('build/replay.so')if a.actor=='official'or a.backend=='sdk' else V2[a.actor]/'by-file/file.so'
    record=dict(actor=a.actor,policy=sha(source(a.actor)),runtime=sha(runtime),seconds=a.seconds,seed=a.seed,
        inputs={str(t):sha(t)for t in [P/Path(__file__).name,P/'seat270.py',P/'sdkA88.py',Path('s10/sdk_replay.py'),Path('baseline.py')]},
        names=JOINTS,cases=cases)
    emit(a.out/'plan.json',js(record),a.verify)
    tasks=[(a,row,i)for row in cases for i in range(3)]
    print('start',a.actor,len(tasks))
    if a.actor in V2 and a.backend=="native":load_fast(V2[a.actor],source(a.actor))
    root=mp.get_context('fork')
    with root.Pool(a.workers,initializer=init,initargs=(a.actor,a.backend))as pool:
        rows=[]
        for i,r in enumerate(pool.imap(one,tasks)):
            rows.append(r)
            if i<4 or i%5==0:print(i,r['case'],r['axis'],r['success'],*[round(r[q],6)for q in ('speed','minimum1','minimum200','rms')],round(time.monotonic()-tic,1))
    emit(a.out/'trials.csv',encode(rows),a.verify)
    print('verified'if a.verify else 'complete',len(rows),sum(y['success']for y in rows),sha(a.out/'trials.csv'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('actor',choices=['official',*V2])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--draws',type=int,default=18)
    p.add_argument('--seed',type=int,default=11013589)
    p.add_argument('--seconds',type=int,default=12)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--replay',nargs='*',type=int,default=[])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--backend',choices=['native','sdk'],default='native')
    main(p.parse_args())
