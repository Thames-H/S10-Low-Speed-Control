"""GPU evolution of stance, contact timing and feedback using closed-loop reward.

Each worker on a different GPU fits one axis. MuJoCo executes the original
rigid body model and PD substeps on CPU. All policy, rewards, sampling and
covariance updates run on the assigned GPU. Observations match the SDK.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from .control import BASIC,GEOMETRY,TRIMS,KEYS,V3_KEYS,V4_KEYS,V5_KEYS,FIT_KEYS,param_table,Stride
from .batch import Starts,Domain

AXES=('forward','lateral','turn')
TRAIN=(Domain(),
       Domain(friction=.74,mass=.6,com=.008,kp=.94,kd=1.06,wheel=.94,latency=3,loss=.024,arm=.0004),
       Domain(friction=1.12,mass=-.4,com=-.010,kp=1.07,kd=.96,latency=2,loss=.016),
       Domain(friction=.85,mass=1.,com=-.012,kp=1.,kd=1.08,wheel=1.05,latency=5,loss=.033),
       Domain(friction=1.23,mass=.25,com=.014,kp=.9,kd=1.04,wheel=.9,latency=2,arm=.0007),
       Domain(friction=.92,mass=-.7,com=.018,kp=1.03,kd=.97,wheel=1.09,latency=4,loss=.018))
DEV=dict(hip=.024,bias=.014,height=.0035,pitch=.011,freq=.155,swing=.044,lift=.00145,
         width=.055,y_gain=.24,w_gain=.28,x_gain=.024,w_wheel=.43,com=.017,
         sag=.063,d_vel=.35,d_acc=.3,load=.072,lead=.016,move=.043,rate=.14,
         roll_k=.2,roll_d=.016,yaw_d=.024,yaw_w=.52,roll_f=57.,roll_v=6.0,
         pitch_f=62.,pitch_v=5.,shift=.012,offset=.06,skew=.09,ff_x=.018,rise=.075,shape=.23)
DEV.update(dict(entry=.36,cap=1.15,adapt=.21,ratecap=.007,abias=.014,start_z=.003,contact=.19,extend=.0025,shift_f=.009,k_bias=.012))
DEV.update({k:(.55 if i%3==0 else .25) for i,k in enumerate(TRIMS)})
DEV.update(speed_feedback=.22,integral=.07,forget=.045,yaw_feedback=.24,yaw_integral=.095,yaw_forget=.052)
DEV.update(round_step=.40,round_load=.45,round_lift=.40,drive_cap=.16)
DEV.update(loop=.048,leak=.009,limit=.011,wheel_mix=.47,estimate=.042)
DEV.update(soft_pitch=.31,soft_limit=.29,follow_wheel=.24,follow_rate=.16,lowpass_knee=.19)
DEV.update(yaw_pre=.45,yaw_servo=.46)
ACTIVE=[set('hip bias height pitch x_gain sag load rate roll_k roll_d yaw_d yaw_w roll_f roll_v pitch_f pitch_v cap adapt ratecap contact'.split()),
        set(FIT_KEYS)-{'x_gain','com','skew','w_gain','w_wheel'},
        set(FIT_KEYS)-{'x_gain','offset','y_gain','ff_x'}]

ACTIVE[0].update(list(TRIMS)+['speed_feedback','integral','forget'])
for names in ACTIVE[1:]:
    names.difference_update(['speed_feedback','integral','forget','drive_cap'])

class Evolution:
    """Positive, weighted covariance adaptation with paired normal samples."""
    def __init__(self,dim,pop,device,sigma=1.):
        self.dev=device
        self.n=dim
        self.pop=pop
        self.mu=pop//3
        w=(math.log(self.mu+.5)-torch.arange(1,self.mu+1,dtype=torch.double,device=device).log())
        self.w=w/w.sum()
        self.eff=float(1./self.w.square().sum())
        self.cc=(4+self.eff/dim)/(dim+4+2*self.eff/dim)
        self.cs=(self.eff+2)/(dim+self.eff+5)
        self.c1=2/((dim+1.3)**2+self.eff)
        self.cm=min(1-self.c1,2*(self.eff-2+1/self.eff)/((dim+2)**2+self.eff))
        self.ds=1+2*max(0,math.sqrt((self.eff-1)/(dim+1))-1)+self.cs
        self.chi=math.sqrt(dim)*(1-1/(4*dim)+1/(21*dim*dim))
        self.center=torch.zeros(dim,device=device,dtype=torch.double)
        self.cov=torch.eye(dim,device=device,dtype=torch.double)
        self.pc=torch.zeros_like(self.center);self.ps=self.pc.clone()
        self.sigma=sigma;self.t=0
    def ask(self):
        eig,rot=torch.linalg.eigh(self.cov)
        root=eig.clamp(min=1e-9).sqrt()
        samples=torch.randn((self.pop//2,self.n),dtype=torch.double,device=self.dev)
        self.inv=(rot/root)@rot.T
        self.delta=(torch.cat((samples,-samples),0)*root)@rot.T
        return torch.cat((self.center[None],self.center[None]+self.delta*self.sigma),0)
    def update(self,loss):
        self.t+=1
        elite=self.delta[loss.argsort()[:self.mu]]
        step=self.w@elite
        self.center=self.center+self.sigma*step
        self.ps=(1-self.cs)*self.ps+math.sqrt(self.cs*(2-self.cs)*self.eff)*(self.inv@step)
        norm=self.ps.norm().item()
        h=float(norm/math.sqrt(1-(1-self.cs)**(2*self.t))<(1.4+2/(self.n+1))*self.chi)
        self.pc=(1-self.cc)*self.pc+h*math.sqrt(self.cc*(2-self.cc)*self.eff)*step
        self.cov=((1-self.c1-self.cm+(1.-h)*self.c1*self.cc*(2-self.cc))*self.cov+
                  self.c1*torch.outer(self.pc,self.pc)+self.cm*(elite.T*self.w)@elite)
        self.sigma=min(1.2,max(.035,self.sigma*math.exp(self.cs/self.ds*(norm/self.chi-1))))

def load_params(path=None):
    table=param_table()[2:]
    if path:
        params=json.loads(Path(path).read_text())['parameters']
        for i,key in enumerate(AXES):
            for k,v in params[key].items():
                table[i,KEYS.index(k)]=v
    return table

def reference(axis,device):
    path=Path('results/official-flat/summary.json')
    row=json.loads(path.read_text())['cases']['physical_'+('x','y','yaw')[axis]]
    return torch.tensor(row['torque_rms_per_joint'],dtype=torch.float32,device=device)

def score(log,cmd,axis,ref,robust=1.,thermal=1.,smoothness=1.):
    # log: time, population, channels. Distinguish getting started from
    # tracking a stable direction. Avoid inferring motion from a single step.
    hist=log[60:]
    mean=log[:,:,:3].mean(0)
    vel=hist[:,:,:3].mean(0)
    dev=hist[:,:,:3].std(0)
    target=cmd[:,axis]
    idx=[k for k in range(3) if k!=axis]
    def huber(x):return (1.+x.square()).sqrt()-1.
    def rms(x):return x.square().mean(0).sqrt()
    unit=(target.abs()*.054+.00085)*robust
    loss=3.1*huber((vel[:,axis]-target)/unit)+2.8*huber((mean[:,axis]-target)/unit)
    scale=(.003,.0035,.0085)
    for k in idx:
        loss+=1.7*huber(vel[:,k]/(scale[k]*robust))+1.5*huber(mean[:,k]/(scale[k]*robust))
    # Penalize drift over the whole interval including spin-up.
    pos_err=(log[:,:,:3]-cmd[None]).cumsum(dim=0)*.02
    loss+=.8*huber(rms(pos_err[:,:,axis])/(.015*robust))
    for k in idx:
        loss+=.8*huber(rms(pos_err[:,:,k])/((.011 if k<2 else .028)*robust))
    torque=log[:,:,12:28].mean(0).sqrt()
    t_all=torque.square().mean(1).sqrt()
    t_max=torque.amax(1)
    individual=(torque-ref).clamp(min=0.)
    peak=log[:,:,10].amax(0)
    heat=(.58*t_all+.5*t_max+1.3*individual.square().sum(1).sqrt()+
          .82*individual.amax(1)+.13*(peak-10.).clamp(min=0.)+.028*log[:,:,11].mean(0))
    loss+=heat*thermal
    # Smooth transitions in velocity, attitude, leg speed and joint setpoints.
    roll=hist[:,:,4:6].norm(dim=2)
    max_tilt=log[:,:,4:6].norm(dim=2).amax(0)
    gyro=(hist[:,:,6:8].square().sum(dim=2).mean(0)).sqrt()
    dv=rms(log[:,:,9])
    grip=hist[:,:,44].mean(0).sqrt()
    softness=(.5*dev[:,0]/.01+.85*dev[:,1]/.021+1.4*dev[:,2]/.075+
              1.05*gyro/.115+58.*rms(roll)+22.*max_tilt+.90*dv/.108+
              .75*grip/.5+.50*rms(log[:,:,45])/.017+.35*rms(hist[:,:,47])/.025)
    loss+=smoothness*softness
    loss+=30.*(max_tilt-.08).clamp(min=0.)+50.*(.385-log[:,:,3].amin(0)).clamp(min=0.)
    loss+=100.*(log[:,:,46].amax(0)>0.)
    bad=(log[:,:,3].amin(0)<.25)|(log[:,:,4:6].norm(dim=2).amax(0)>.7)
    loss=torch.where(bad,loss+100.,loss).nan_to_num(nan=1e5,posinf=1e5)
    stats=torch.cat((mean,vel,dev,torch.stack((max_tilt,gyro,dv,t_all,t_max,peak,heat,softness),1)),1)
    return loss,stats

class Driver:
    def __init__(self,n,prior,device,adaptive=False,*,model=None,extra_columns=0):
        self.actor=(Stride(prior,adaptive=adaptive) if model is None else model).to(device).eval()
        self.obs=torch.zeros((n,57),device=device)
        self.obs[:,7]=.05
        self.params=param_table()[3].to(device)[None].repeat(n,1)
        if extra_columns:
            self.params=torch.nn.functional.pad(self.params,(0,extra_columns))
        self.graph=None
        if str(device).startswith('cuda'):
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4): self.actor(self.obs,self.params)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.action=self.actor(self.obs,self.params).contiguous()
    def rollout(self,batch,cmd,par,steps,noise_seed=15243,track_contact=False,*,input_noise=None):
        batch.obs[:,6:9]=cmd.cpu().numpy()
        self.params.copy_(par)
        log=np.empty((steps,len(cmd),48),dtype='f')
        if track_contact:loads=np.empty((steps,len(cmd),10),dtype='f')
        # Common random numbers reduce noise in pairwise comparisons.
        levels=np.asarray([batch.starts.domains[j].sensor for j in batch.ids],dtype='f')
        noise=None
        if input_noise is not None:
            if (input_noise.shape!=(steps,len(cmd),57) or input_noise.dtype!=np.float32 or
                    np.any(input_noise[:,:,6:9]) or np.any(input_noise[:,:,21:25]) or
                    np.any(input_noise[:,:,41:]) or not np.isfinite(input_noise).all()):
                raise ValueError('Expected finite sensor noise only')
            noise=input_noise
        elif np.any(levels):
            from .validate import observe_noise
            if np.ndim(noise_seed)==0:
                noise=observe_noise(steps,1.,noise_seed)[:,None,:]*levels[None,:,None]
            else:
                seeds=np.asarray(noise_seed)
                if seeds.shape!=(len(cmd),) or seeds.dtype.kind not in 'iu':
                    raise ValueError('Need an integer sensor seed per batch member')
                noise=np.empty((steps,len(cmd),57),dtype='f')
                for seed in np.unique(seeds):
                    ids=seeds==seed
                    noise[:,ids,:]=observe_noise(steps,1.,int(seed))[:,None,:]*levels[None,ids,None]
        for t in range(steps):
            obs=batch.obs if noise is None else batch.obs+noise[t]
            self.obs.copy_(torch.from_numpy(obs))
            if self.graph is None:self.action=self.actor(self.obs,self.params).contiguous()
            else:self.graph.replay()
            if track_contact:log[t]=batch.step(self.action.cpu().numpy(),loads[t])
            else:log[t]=batch.step(self.action.cpu().numpy())
        if track_contact:return torch.from_numpy(log).to(cmd.device),torch.from_numpy(loads).to(cmd.device)
        return torch.from_numpy(log).to(cmd.device)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--axes',default='12')
    ap.add_argument('--prior',type=Path,default=Path('models/prior/inverse7.pt'))
    ap.add_argument('--params',type=Path)
    ap.add_argument('--pop',type=int,default=28)
    ap.add_argument('--gens',type=int,default=150)
    ap.add_argument('--length',type=int,default=240)
    ap.add_argument('--dt',type=float,default=.001)
    ap.add_argument('--workers',type=int,default=7)
    ap.add_argument('--thermal',type=float,default=1.)
    ap.add_argument('--smooth',type=float,default=1.)
    ap.add_argument('--robust',type=float,default=.4)
    ap.add_argument('--sigma',type=float,default=.82)
    ap.add_argument('--seed',type=int,default=501)
    ap.add_argument('--adaptive',action='store_true')
    ap.add_argument('--trim',action='store_true',help='fit additive PD trims and emphasize per-joint loads')
    ap.add_argument('--drive',action='store_true',help='tune only forward support, PI and trim')
    ap.add_argument('--rounded',action='store_true',help='fit smooth stroke, lift and support profiles')
    ap.add_argument('--feedback',action='store_true',help='adapt the stride using leg odometry and gyroscope')
    ap.add_argument('--compliance',action='store_true',help='allow front pitch relief and wheel tracking')
    ap.add_argument('--quiet',type=float,default=0.,help='extra weight on the measured same-speed gait metrics')
    ap.add_argument('--stress',action='store_true',help='also train with heavy payload and alternative contacts')
    ap.add_argument('--gait',type=float,default=0.,help='encourage quieter leg movement and less rolling while stepping')
    ap.add_argument('--load-weight',type=float,default=1.)
    args=ap.parse_args()
    start=time.monotonic()
    card=int(os.environ['S10_CARD'])
    axis=int(args.axes[card-6]); tag=AXES[axis]
    if not (torch.cuda.device_count()==1 and card in (6,7) and args.pop%2==0):
        raise RuntimeError('Expected one isolated GPU per worker and even population')
    out=Path(os.environ['S10_RUN'])
    dev='cuda:0'
    print('device',card,torch.cuda.get_device_properties(dev),tag,vars(args))
    torch.manual_seed(args.seed+card)
    rng=np.random.default_rng(args.seed+card)
    pop=args.pop+1
    driver=Driver(pop*2,args.prior,dev,args.adaptive)
    if not args.adaptive:
        ACTIVE[axis].intersection_update(BASIC)
    elif not args.trim:
        ACTIVE[axis].intersection_update(GEOMETRY)
    elif not args.rounded:
        ACTIVE[axis].intersection_update(V3_KEYS)
    elif not args.feedback:
        ACTIVE[axis].intersection_update(V4_KEYS)
    elif axis==1:
        ACTIVE[axis].discard('wheel_mix')
    elif axis==2:
        ACTIVE[axis].discard('estimate')
    if not args.compliance:
        ACTIVE[axis].intersection_update(V5_KEYS)
    if args.trim and args.drive:
        ACTIVE[axis].intersection_update(set(TRIMS)|{'x_gain','speed_feedback','integral','forget','cap','rate','ratecap','sag','adapt'})
    base=load_params(args.params)[axis].to(dev)
    ref=reference(axis,dev)
    table=param_table().to(dev)
    index=torch.tensor([i for i,key in enumerate(KEYS) if key in ACTIVE[axis]],device=dev)
    scales=torch.tensor([DEV[k] for k in KEYS if k in ACTIVE[axis]],device=dev)
    opt=Evolution(len(index),args.pop,dev,args.sigma)
    domains=TRAIN
    if args.stress:
        domains+=(
            Domain(mass=1.4,com=-.008,friction=.94,kp=.96,wheel_shape='capsule',latency=3),
            Domain(mass=2.6,com=-.009,kp=1.02,loss=.024,latency=2),
            Domain(friction=1.14,kp=1.04,wheel_shape='sphere',solref=.82),
            Domain(mass=-.4,friction=.71,kp=1.07,kd=1.02,com=-.008,wheel_shape='capsule'),
            Domain(friction=.96,kp=.92,kd=.95,loss=.08,solref=1.35,latency=4))
    starts=Starts(domains,dt=args.dt)
    print('starts ready',round(time.monotonic()-start,1))
    history=[]
    for gen in range(args.gens):
        z=opt.ask()
        params=base.repeat(pop,1)
        params[:,index]+=z.float()*scales
        params=params.clamp(table[0],table[1])
        # Same perturbations for the whole population, plus a fixed nominal
        # rollout every generation to track the requested 0.05 command.
        dom=int(rng.integers(1,len(domains))) if gen%4!=2 else 0
        flip=-1. if gen%5 in (2,4) else 1.
        alt=flip*float(rng.choice([.035,.045,.05,.05,.05,.057,.063]))
        cmd=torch.zeros((pop*2,3),device=dev)
        cmd[:pop,axis]=.05
        cmd[pop:,axis]=alt
        batch=starts.batch([0]*pop+[dom]*pop,args.workers)
        length=max(125,args.length+int(rng.integers(-24,25)))
        log=driver.rollout(batch,cmd,params.repeat(2,1),length)
        del batch
        loss,stats=score(log[:,:pop],cmd[:pop],axis,ref,1.,args.thermal,args.smooth)
        other,stat2=score(log[:,pop:],cmd[pop:],axis,ref,1.65,args.thermal,args.smooth)
        if args.trim:
            # Absolute load increments are emphasized over tiny, ill-defined
            # ratios at joints where the factory RMS is close to zero.
            def extra(h,target):
                rms=h[:,:,12:28].mean(0).sqrt()
                over=(rms-ref+.065).clamp(min=0.)
                # Also check early vs late to discourage heating during entry.
                late=(h[len(h)//2:,:,12:28].mean(0).sqrt()-ref+.025).clamp(min=0.)
                delta=(over.sum(1)*2.5+over.square().sum(1)*5.+over.amax(1)*4.+late.amax(1)*2.)
                if axis==0:
                    delta+=4.*h[:,:,9].square().mean(0).sqrt()/.008+1.5*h[:,:,4:6].norm(dim=2).amax(0)/.008
                    delta+=.65*(h[:,:,:3].mean(0)[:,0]-target[:,0]).abs()/.0007
                elif args.gait>0:
                    # Explicit cost on the speed ripple, changes of joint
                    # velocity and power in a stride. Separate very lightly
                    # loaded actuators from the major support joints.
                    move=h[75:]
                    ripple=move[:,:,:3].std(0)
                    sharp=move[:,:,9].square().mean(0).sqrt()
                    gyro=move[:,:,6:8].square().sum(2).mean(0).sqrt()
                    step=(1.5*sharp/.11+move[:,:,11].mean(0)/3.8+gyro/.073+
                          .7*ripple[:,1]/.019+ripple[:,2]/.045+
                          .6*(h[:,:,10].amax(0)-7.).clamp(min=0.)+
                          .6*h[:,:,4:6].norm(dim=2).amax(0)/.014)
                    step+=1.3*(rms[:,7]-ref[7]).clamp(min=0.)/.08
                    if args.quiet:
                        ref_delta=.141 if axis==1 else .072
                        dv=h[:,:,9].square().mean(0).sqrt()
                        # Same-speed comparison is auxiliary. The regular
                        # losses above continue to use the same command.
                        ratio=dv/ref_delta
                        spike=(h[:,:,9].amax(0)-.47).clamp(min=0.)
                        quiet=2.*ratio+4.*(ratio-.92).clamp(min=0.)+4.*spike
                        quiet+=.7*move[:,:,47].square().mean(0).sqrt()/.016
                        quiet+=.9*ripple[:,1]/.02+1.2*ripple[:,2]/.05
                        quiet+=1.7*(rms[:,7]-ref[7]).clamp(min=0.)/.065
                        quiet+=.4*(h[:,:,10].amax(0)-7.).clamp(min=0.)
                        step+=args.quiet*quiet
                    delta+=args.gait*step
                return delta.nan_to_num(nan=1e5)
            loss+=args.load_weight*extra(log[:,:pop],cmd[:pop])
            other+=args.load_weight*extra(log[:,pop:],cmd[pop:])*.28
        total=loss+args.robust*other+.025*z.square().sum(1)
        opt.update(total[1:])
        leader=int(torch.argmin(total))
        entry=dict(generation=gen,loss=loss.tolist(),other=other.tolist(),total=total.tolist(),nominal=stats.tolist(),
                   perturbed=stat2.tolist(),domain=dom,alt=alt,sigma=opt.sigma,length=length,params=params.tolist())
        history.append(entry)
        if gen%4==0 or gen==args.gens-1:
            vals=stats[0].cpu().numpy()
            print(f'gen {gen:3} sigma {opt.sigma:.3f} nominal {loss[0]:6.2f} alt {other[0]:6.2f} best {loss[leader]:6.2f}',
                  'avg',np.round(vals[:3],4),'steady',np.round(vals[3:6],4),'std',np.round(vals[6:9],3),
                  'torque',np.round(vals[12:15],2),'sec',round(time.monotonic()-start,1),flush=True)
            with (out/f'search{card}.jsonl').open('a') as fp:
                for item in history:fp.write(json.dumps(item,allow_nan=False)+'\n')
            history.clear()
            torch.save(dict(center=params[0].cpu(),leader=params[leader].cpu(),axis=tag,gen=gen,keys=KEYS),
                       out/f'checkpoint{card}.pt')
    print('DONE',tag,'elapsed',time.monotonic()-start)
if __name__=='__main__':main()
