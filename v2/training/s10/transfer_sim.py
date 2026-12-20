"""Evaluate a high-speed handover starting from a real low-speed rollout.

All options inherit a copy of each pre-switch state. Calibration checks
the transition and the first obstacle only. Final comparisons replay the
complete ONNX policies from identical initial poses in s10.protocol.
"""
from pathlib import Path
import argparse
import copy
import json
import numpy as np
import torch
from torch import nn
import baseline as b
from .batch import Domain,prepare,Batch
from .protocol import Initial
from .terrain import obstacle
from .control import official_net
from .handover import Recovery,settings,table,NAMES

def starts(policy,ticks,kind='step',height=.075,start=1.4,domain=Domain(),axes=(1,2)):
    model=obstacle(height,kind,start)
    if domain!=Domain():domain.apply(model)
    state,obs=prepare(model,b.policy_session(b.POLICY),domain)
    initial=Initial(model,state,obs,domain,20)
    paths=Batch(initial,[0]*len(axes),len(axes))
    paths.obs[:,6:9]=np.eye(3,dtype='f')[list(axes)]*.05
    runtime=b.policy_session(policy)
    steps=[]
    root=copy.copy(initial)
    root.starts=[];root.m=[];root.configs=[];root.obs=[]
    for t in range(1,max(ticks)+1):
        act=np.vstack([runtime.run(None,{'obs':v[None]})[0] for v in paths.obs])
        paths.step(act)
        if t not in ticks:continue
        for j,a in enumerate(axes):
            root.m.append(model)
            root.obs.append(paths.obs[j].copy())
            root.starts.append(copy.copy(paths.ds[j]))
            root.configs.append(domain.config())
            steps.append((a,t))
    root.obs=np.stack(root.obs);root.configs=np.stack(root.configs)
    return root,steps

class Controller(nn.Module):
    def __init__(self,support=False):
        super().__init__()
        self.actor=official_net()
        self.recovery=Recovery({'support':{}} if support else None)
    def forward(self,obs):
        raw=self.actor(obs)
        used,out=self.recovery(obs,raw,raw)
        return out,used

class Replay:
    def __init__(self,init,count,workers,device,speed=.85,support=False):
        self.dev=device
        self.n=count
        self.cases=len(init.m)
        self.speed=speed
        self.sim=Batch(init,np.tile(np.arange(self.cases),count),workers)
        self.model=Controller(support=support).eval().to(device)
        self.obs=torch.zeros(count*self.cases,57,device=device)
        self.params=self.model.recovery.params.repeat(count*self.cases,1)
        self.model.recovery.params=self.params
        self.feedback=None
        if support:
            helper=self.model.recovery.support
            self.feedback=helper.params.repeat(count*self.cases,1)
            helper.params=self.feedback
        self.graph=None
        if str(device).startswith('cuda'):
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):self.model(self.obs)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.buffers=self.model(self.obs)
        self.origin=torch.tensor(np.array([d.qpos[:2] for d in init.starts]),device=device,dtype=torch.float32)
        self.heading=torch.tensor([b.pose(d.qpos)[3] for d in init.starts],device=device,dtype=torch.float32)

    def run(self,par,steps=180,feedback=None):
        self.sim.reset()
        self.sim.obs[:,6:9]=[self.speed,0.,0.]
        self.params.copy_(par.repeat_interleave(self.cases,0))
        if (self.feedback is None)!=(feedback is None):
            raise ValueError('Feedback parameters must match controller')
        if feedback is not None:self.feedback.copy_(feedback.repeat_interleave(self.cases,0))
        # The fast diagnostic controller is only valid for the guarded
        # straight positive command in s10.transition.
        if self.speed<.19:raise ValueError('Need a positive forward handover')
        history=np.empty((steps,len(self.obs),48),'f')
        extra=torch.empty((steps,len(self.obs),3),device=self.dev)
        for t in range(steps):
            self.obs.copy_(torch.from_numpy(self.sim.obs))
            if self.graph is None:out,used=self.model(self.obs)
            else:
                self.graph.replay()
                out,used=self.buffers
            history[t]=self.sim.step(out.contiguous().cpu().numpy())
            extra[t,:,0]=used[:,0]
            extra[t,:,1]=(.05+(self.obs[:,9:21:3]*self.model.recovery.side).mean(1))
            extra[t,:,2]=(self.obs[:,41:53]-out[:,:12]).abs().amax(1)
        h=torch.from_numpy(history).to(self.dev)
        h=torch.cat([h,extra],2).reshape(steps,self.n,self.cases,-1)
        end=np.stack([d.qpos[:2] for d in self.sim.ds]).astype('f')
        return h,torch.from_numpy(end).to(self.dev).reshape(self.n,self.cases,2)

METRICS=['end_x','end_y','angle','heading','y_change','distance','tilt','speed','gyro','dv',
         'peak','rms','power','duration','camber','leg_delta','max_yaw_rate','stall','invalid']

def measure(h,end):
    w=h[:55]
    z=h[:67]
    hd=(z[:,:,:,2]*.02).cumsum(0)
    angle=hd[-1]
    heading=hd.abs().amax(0)
    mid=hd-.01*z[:,:,:,2]
    vx,vy=z[:,:,:,:2].unbind(3)
    y=((vx*mid.sin()+vy*mid.cos())*.02).cumsum(0)
    x=((vx*mid.cos()-vy*mid.sin())*.02).cumsum(0)
    tilt=z[:,:,:,4:6].norm(dim=3).amax(0).clamp(max=1.).asin().rad2deg()
    speed=z[-15:,:,:,0].mean(0)
    gyro=z[:,:,:,6:8].square().sum(3).mean(0).sqrt()
    dv=z[:,:,:,9].square().mean(0).sqrt()
    peak=z[:,:,:,10].amax(0)
    rms=z[:,:,:,12:28].mean((0,3)).sqrt()
    work=z[:,:,:,11].mean(0)
    duration=h[:,:,:,48].sum(0)*.02
    camber=z[-8:,:,:,49].mean(0)
    leg_delta=z[:,:,:,50].amax(0)
    wz=w[:,:,:,2].abs().amax(0)
    stalled=h[-25:,:,:,0].mean(0)<.20
    invalid=(h[:,:,:,3].amin(0)<.27)|(h[:,:,:,4:6].norm(dim=3).amax(0)>.58)|(h[:,:,:,46].amax(0)>0)
    return torch.stack([end[:,:,0],end[:,:,1],angle,heading,y.abs().amax(0),x[-1],tilt,
              speed,gyro,dv,peak,rms,work,duration,camber,leg_delta,wz,stalled,invalid],2)

def sweep():
    yield {}
    for end,opening,delta in [(-.053,.053,.005),(-.026,.049,.007),(-.001,.06,.004),
            (.017,.068,.0045),(-.03,.055,.009),(.041,.085,.005),(.026,.055,.0074)]:
        for rate,drive,mix,damper in [(.14,.72,.85,1.23),(.35,.46,.42,.35),(.23,.9,.94,.12),(.46,.65,.97,1.8)]:
            for front,sag,tilt,side in [(0.,.0,.0,.0),(-.021,-.009,.014,-.017),
                    (.022,.009,-.023,.014),(.008,-.026,-.013,.0),(-.013,.029,.018,.008)]:
                yield dict(end=end,opening=opening,speed=delta,gain=rate,wheel=.5,drive=drive,
                        mix=mix,damping=damper,front=front,sag=sag,sag_front=tilt,sag_side=side)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--options',type=Path)
    p.add_argument('--level',type=float,default=.075)
    p.add_argument('--kind',choices=['step','stairs','beam','flat'],default='step')
    p.add_argument('--start',type=float,default=1.4)
    p.add_argument('--ticks',nargs='+',type=int,default=[100,250])
    p.add_argument('--steps',type=int,default=170)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--device',default='cpu',choices=['cpu'])
    p.add_argument('--speed',type=float,default=.85)
    args=p.parse_args()
    if args.steps<80 or min(args.ticks)<1:p.error('Insufficient steps')
    options=list(sweep()) if not args.options else json.loads(args.options.read_text())['options']
    par=torch.stack([settings(row) for row in options])
    init,items=starts(args.policy,args.ticks,kind=args.kind,height=args.level,start=args.start)
    sim=Replay(init,len(par),args.workers,args.device,args.speed)
    h,pos=sim.run(par,args.steps)
    z=measure(h,pos)
    proof=dict(cases=items,fields=METRICS,options=options,metrics=z.tolist(),kind=args.kind,
               height=args.level,start=args.start,steps=args.steps,policy=str(args.policy),speed=args.speed)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(proof,allow_nan=False)+'\n')
    print('first obstacle check',len(par),'all clear',int((pos[:,:,0]>args.start+.36).all(1).sum()),
          'falls',int(z[:,:,-1].sum()))

if __name__=='__main__':main()
