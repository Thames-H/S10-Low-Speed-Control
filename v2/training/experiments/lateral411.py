"""Targeted lateral gait search with fixed starting poses and disturbance schedules.

All rankings are development measurements. Final actors are always rechecked
as unbatched, SDK-shaped ONNX. The reference and every proposal are measured
from identical poses with identical sensor noise.
"""
from pathlib import Path
from hashlib import sha256
import argparse,csv,io,json,math,time
import numpy as np
import torch
import onnxruntime as ort
import baseline as b
from s10.batch import Domain,Starts
from s10.control import KEYS,CONFIG
from s10.search import load_params,Evolution,Driver
from s10.validate import observe_noise
from s10.sdk_replay import seated_starts

P=Path('experiments')
S=P/'stage411'
START=P/'s392a.json'
AX=1
def read(p):return json.loads(p.read_bytes())
def sha(p):return sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(d,f,allow_nan=False)
def csvwrite(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

# Units are increments in the original policy parameterization.
YAW=dict(loop=.013,head_early=.016,head_start=.115,head_damp=.12,
         head_fade=.115,head_cubic=.18,side_rate=.105,side_limit=.018,ff_x=.010,
         x_center=.028,side_roll_zero=.00038,side_roll_margin=.048,
         side_roll_i=.19,side_roll_leak=.00061,side_retain=.012)
OPEN=dict(initial_phase=.034,entry=.19,entry_diag=.035,entry_load=.025,
          entry_height=.00064,entry_steer=.12,entry_twist=.035,
          rise=.042,depart_early=.12,depart_middle=.16,depart_end=.16,
          depart_spin=.154,depart_trim=.025,depart_damp=.08,depart_i_base=.095,
          depart_i_gap=.0029,depart_i_band=.0017,depart_i_scale=.055,depart_lift=.00055,
          depart_stance=.0035,depart_bound=.008,depart_rate=.063,depart_i_contact=.0013)
GAIT=dict(freq=.039,swing=.022,lift=.00035,width=.025,load=.010,
          lead=.005,roll_k=.014,roll_d=.0039,round_load=.058,round_lift=.055,
          round_step=.068,y_gain=.028,y_damp=.039,lowpass_knee=.024,
          side_gain=.0032,side_leak=.00048,side_speed_limit=.005,estimate=.0032,
          bias=.0016,hip=.0042,shift=.0032,shift_f=.003,
          height=.00021,adapt=.012,share_rear=.045,flex_hr=.074,flex_fl=.082,
          angle_fl=.008,angle_hr=.0041)
PRESETS={'heading':YAW,'opening':{**YAW,**OPEN},'full':{**YAW,**OPEN,**GAIT},'gait':{**YAW,**GAIT}}
def bounds(origin,spans):
    indices=[KEYS.index(k) for k in spans]
    span=np.array(list(spans.values()))
    lo,hi=np.array([CONFIG[k][:2]for k in spans]).T
    x=origin[indices]
    if not np.all((lo-1e-6<=x)&(x<=hi+1e-6)):raise ValueError('initial bound')
    return indices, span,np.maximum(lo,x-3.5*span),np.minimum(hi,x+3.5*span)

def context(name):
    if name.startswith('seat'):
        return seated_starts(delay=int(name[4:])),0
    if name=='flat':return Starts(),0
    if name=='lag':return Starts([Domain(latency=7)]),0
    if name=='grip':return Starts([Domain(friction=1.19,mass=1.54,latency=4,sensor=.41)]),182259
    if name=='light':return Starts([Domain(friction=.655,mass=-.19,kp=.941,kd=.987,latency=3,sensor=.54)]),91327
    if name=='round':return Starts([Domain(wheel_shape='capsule')]),0
    if name.startswith(('screen.','replicate.')):
        setname,idx=name.split('.')
        d,=[t for t in read(P/f'stage356/{setname}.json')['trials'] if t['label']==idx]
        return Starts([Domain(**d['domain'])],settle=d['settle']),int(d['seed'])
    raise ValueError(name)

def load_world(name,steps,cmd=.05):
    init,seed=context(name)
    dom=init.domains[0]
    noise=observe_noise(steps,1.,seed)*np.float32(dom.sensor)
    ref=b.policy_session(b.POLICY)
    sim=init.batch([0],1)
    sim.obs[0,7]=cmd
    ref_log=np.empty((steps,48),dtype='f')
    for t in range(steps):
        act=ref.run(None,{'obs':sim.obs+noise[t:t+1]})[0]
        ref_log[t]=sim.step(act)[0]
    if np.any(ref_log[:,46])or not np.isfinite(ref_log).all():raise ValueError('stock')
    return init,noise,ref_log

def make_dynamic(n):
    # One compiled actor reused for the entire CPU development sweep.
    # Inputs include search parameters only during training.
    example=torch.zeros(n,57);example[:,5]=-1.;example[:,7]=.05
    x=load_params(START)[1:2].repeat(n,1)
    driver=Driver(n,'models/prior/inverse7.pt','cpu',True)
    buf=io.BytesIO()
    torch.onnx.export(driver.actor,(example,x),buf,input_names=['obs','par'],
           output_names=['actions'],opset_version=18,dynamo=False,do_constant_folding=True)
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    sg=ort.InferenceSession(buf.getvalue(),cfg,providers=['CPUExecutionProvider'])
    def act(obs,par):
        return torch.from_numpy(sg.run(None,{'obs':obs.numpy(),'par':par.numpy()})[0])
    driver.actor=act
    return driver

def metrics(h,ref,cmd=.05):
    h=h.astype('d');ref=ref.astype('d')
    n=len(h)
    if n<150 or not np.isfinite(h).all():raise ValueError('nonfinite')
    def rms(v):return np.sqrt(np.mean(v*v,axis=0))
    def top(v):return abs(v).max(axis=0)
    def body(v):return np.vstack((np.zeros_like(v[:1]),np.cumsum(v,0)))*.02
    yaw=body(h[:,:,2])
    xy=body((h[:,:,0]+1j*h[:,:,1])*np.exp(.5j*(yaw[1:]+yaw[:-1])))
    y=body(h[:,:,1])
    m=body(h[:,:,12:28])*50.
    base=np.vstack((np.zeros((1,16)),np.cumsum(ref[:,12:28],0)))
    delta=np.sqrt(m[-1]/n)-np.sqrt(base[-1]/n)
    w=min(n,250)
    span=np.sqrt(np.maximum(0.,(m[w:]-m[:-w])/w))-np.sqrt(np.maximum(0.,(base[w:]-base[:-w])/w))[:,None,:]
    j=np.minimum(130,n-1);zz=h[j:];wide=np.linalg.norm(h[:,:,4:6],axis=2)
    rate=np.linalg.norm(h[:,:,6:8],axis=2)
    d1=y[50:]-y[:-50];d2=(y[10:]-y[:-10])*5
    early=min(150,n)
    return dict(upright=((h[:,:,3].min(0)>.25)&(wide.max(0)<.62)&(h[:,:,46].max(0)==0)).astype(int),
        mean=y[-1]*50/n, steady=zz[:,:,1].mean(0),world=xy[-1].imag*50/n,
        first=y[50],first2=y[100]/2,minimum=d1.min(0),maximum=d1.max(0),weak=np.argmin(d1,axis=0)/50,
        min02=d2.min(0),rmse02=rms(d2-cmd),back=(h[:,:,1]<0).mean(0),
        dx=top(xy.real),endx=xy[-1].real,xrms=rms(xy.real),dxearly=top(xy.real[:early]),
        gap=top(y-np.arange(n+1)[:,None]*.02*cmd),yaw=top(yaw),yawend=yaw[-1],yawearly=top(yaw[:early]),
        yawlate=top(yaw[j:]),yawrms=rms(yaw),yawrate=rms(h[:,:,2]),yawrsteady=rms(zz[:,:,2]),
        vxrms=rms(h[:,:,0]),vyrms=rms(h[:,:,1]-cmd),wave=rms(zz[:,:,1]-cmd),
        gyro=rms(rate),gyrolate=rms(rate[j:]),tilt=wide.max(0),tiltrms=rms(wide),
        vz=rms(h[:,:,47]),dv=rms(h[:,:,9]),step=rms(h[:,:,45]),
        effort=np.sqrt(m[-1].mean(1)/n),power=h[:,:,11].mean(0),peak=h[:,:,10].max(0),
        excess=delta.max(1),total=np.maximum(delta,0.).sum(1),joint=np.argmax(delta,axis=1),
        max5=span.max((0,2)),motor5=span.max(0).argmax(1),roll5=span[:,:,:12:4].max((0,2)))

def run(driver,world,params,workers,cmd=.05,trace=False):
    init,noise,stock=world
    n=len(params)
    sim=init.batch([0]*n,workers)
    p=torch.as_tensor(params,dtype=torch.float32)
    obs=torch.tensor([[0.,cmd,0.]]).repeat(n,1)
    h=driver.rollout(sim,obs,p,len(noise),input_noise=np.repeat(noise[:,None],n,axis=1))
    if isinstance(h,torch.Tensor):h=h.numpy()
    report=metrics(h,stock,cmd)
    return (report,h)if trace else report

def cost(stats,mode='full'):
    get=stats.__getitem__
    def above(k,v):return np.maximum(0.,get(k)-v)
    def below(k,v):return np.maximum(0.,v-get(k))
    def gain(k,span):return np.minimum(get(k)/span,10.)
    track=abs(get('mean')-.05)*3650+abs(get('steady')-.05)*2180
    track+=abs(get('first')-.05)*305+gain('gap',.003)+gain('rmse02',.0045)
    track+=below('minimum',.036)*590+above('maximum',.07)*463+below('min02',.006)*248
    steer=get('yaw')*445+get('yawrms')*260+get('yawlate')*160+abs(get('yawend'))*91
    steer+=get('dx')*760+get('xrms')*460+get('yawrate')*55+get('vxrms')*155
    smooth=get('gyro')*130+get('gyrolate')*127+get('dv')*131+get('vz')*105
    smooth+=get('wave')*307+get('back')*25+get('tilt')*131+get('peak')*.8
    load=above('excess',0.)*208+above('max5',0.)*134+above('roll5',0.)*65
    load+=get('total')*50+get('effort')*5+get('power')*3
    # Relative degradation checks use the unchanged development actor, index zero.
    for key,mul in [('gyro',215),('dv',280),('wave',266),('peak',.71),('effort',28)]:
        smooth+=above(key,get(key)[0])*mul
    valid=1e4*(1.-get('upright'))+3500*below('minimum',0.)
    if mode=='heading':return 1.9*steer+.79*track+.62*smooth+.56*load+valid
    if mode=='soft':return .75*steer+track+1.96*smooth+.87*load+valid
    if mode=='walk':return .9*steer+1.76*track+1.16*smooth+.69*load+valid
    return 1.25*steer+track+smooth+load+valid

def rows(stats,g,scene):
    return [dict(gen=g,scene=scene,slot=i,**{k:v[i].item() for k,v in stats.items()})for i in range(len(next(iter(stats.values()))))]

@torch.no_grad()
def fit(args):
    torch.set_num_threads(1)
    folder=args.out
    folder.mkdir(parents=True,exist_ok=False)
    tic=time.monotonic()
    initial=load_params(args.source)[1].numpy()
    preset=PRESETS[args.preset]
    indices,sizes,lo,hi=bounds(initial,preset)
    n=args.pop+2
    dev=Evolution(len(indices),args.pop,'cpu',args.sigma)
    fixed=load_params(START)[1].numpy()
    save(folder/'plan.json',dict(seed=args.seed,span=preset,source=str(args.source),source_sha=sha(args.source),
          anchor=sha(START),seconds=args.seconds,modes=args.modes,pop=args.pop,gens=args.gens,
          scenes=args.scenes,sigma=args.sigma,keys=KEYS,controller=sha(Path('s10/control.py')),script=sha(Path(__file__))))
    driver=make_dynamic(n)
    worlds={}
    for g in range(args.gens):
        torch.manual_seed(args.seed+g*2441)
        step=dev.ask().numpy()
        params=np.repeat(initial[None],n,axis=0)
        params[1:,indices]=np.clip(initial[indices]+step*sizes,lo,hi)
        params[0]=fixed
        mode=args.modes[g%len(args.modes)]
        costs=[];records=[]
        label=args.scenes[g%len(args.scenes)]
        labels=['flat']+([label] if label!='flat' else [])
        for name in labels:
            if name not in worlds:worlds[name]=load_world(name,args.seconds*50)
            stats=run(driver,worlds[name],params,args.workers)
            costs.append(cost(stats,mode))
            records+=rows(stats,g,name)
        score=np.average(costs,axis=0,weights=[1.,args.factor][:len(labels)])
        if not np.isfinite(score).all():raise ValueError('invalid')
        dev.update(torch.as_tensor(score[2:],dtype=torch.double))
        winner=2+score[2:].argmin()
        np.savez_compressed(folder/f'population-{g:03}.npz',values=params,score=score)
        csvwrite(folder/f'measures-{g:03}.csv',records)
        r=records[winner]
        print(g,label,mode,'score',np.round(score[[0,1,winner]],3),'best',winner,
           'nominal',np.round([r[k] for k in ('mean','minimum','min02','dx','yaw','wave','gyro','dv','excess')],5),
           'sigma',round(dev.sigma,4),'elapsed',round(time.monotonic()-tic,1),flush=True)

def cli():
    a=argparse.ArgumentParser()
    a.add_argument('--source',type=Path,default=START)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--seed',type=int,default=89171)
    a.add_argument('--sigma',type=float,default=.69)
    a.add_argument('--preset',choices=PRESETS,default='full')
    a.add_argument('--workers',type=int,default=5)
    a.add_argument('--pop',type=int,default=36)
    a.add_argument('--seconds',type=int,default=10)
    a.add_argument('--gens',type=int,default=30)
    a.add_argument('--scenes',nargs='+',default=['seat0','seat8','round','grip','light'])
    a.add_argument('--factor',type=float,default=.8)
    a.add_argument('--modes',nargs='+',default=['full'])
    args=a.parse_args()
    if args.pop<4 or args.pop%2 or args.seconds<4:raise ValueError(args)
    fit(args)

if __name__=='__main__':cli()
