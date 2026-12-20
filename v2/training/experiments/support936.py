"""Refit the disturbed gait after the first contact correction using short, bounded interventions.

Every probe clones the exact pre-inference state of a development SDK
rollout. Subsequent observations and previous actions are recomputed in
closed loop. Use paired signs, no changes to the wheel targets, and
verify every unperturbed suffix against the original trace. Interventions
are simulation-only labels, never applied to a physical robot.
"""
import argparse,copy,multiprocessing as mp,time
from pathlib import Path
import numpy as np,torch
from .sweep905 import engine_for,measure,matrix,link,read,save,sha,P,Packets,suite
from .load740 import build_cases
from .seed640 import sdk
from s10.control import KEYS

STEPS=np.array([.125,.25,.25]*4,'f')/1024.
def basis():
    front=np.array([1.,1.,-1.,-1.])
    side=np.array([1.,-1.,1.,-1.])
    both=front*side
    zero=np.zeros(4);all_legs=np.ones(4)
    B=[]
    for axis,scale in [(all_legs,13),(front,8),(side,8)]:
        B.append(np.stack([axis*scale,zero,zero],1).ravel())
    for flex,scale in [(side,6),(both,6),(front,4),(all_legs,4)]:
        knee=flex*front*scale
        B.append(np.stack([zero,-.5*knee,knee],1).ravel())
    # Probe previously unobserved diagonal abduction and compensating
    # side and fore / hind pitch rotations in the existing actuator frame.
    B.append(np.stack([both*8.,zero,zero],1).ravel())
    B.append(np.stack([zero,all_legs*4.,zero],1).ravel())
    B.append(np.stack([zero,side*4.,zero],1).ravel())
    return np.array(B,dtype='f')
BASIS=basis()
def score_watch(act):
    digits=np.floor(act[:,:12]*4096.)
    bits=digits-2.*np.floor(digits*.5)
    score=(bits@(1<<np.arange(12))-2560.)/511.
    return np.where((score>=0.)&(score<=1.),score,0.)
def shift(q,y,step,limit):
    # Changes by multiples of 64/65536 preserve all low digit fields.
    cur=y[:,:12]
    dx=(cur-q[:,41:53])*STEPS*1024.
    e=cur*STEPS*1024.-q[:,9:21]
    up=np.maximum(0.,np.minimum(limit-dx,.073-e))
    down=np.maximum(0.,np.minimum(limit+dx,.073+e))
    ticks=np.maximum(-np.floor(down/STEPS),np.minimum(np.floor(up/STEPS),np.round(step)))
    z=y.copy()
    z[:,:12]=cur+ticks/1024.
    return z

class Intervention:
    def __init__(self,engine):
        self.engine=engine
        self.point(0,None,0.)
    def point(self,count,move,limit):
        self.left=count;self.move=move;self.limit=limit
    def run(self,names,data):
        y=self.engine.run(names,data)[0]
        if self.left:
            self.left-=1
            y=shift(data['obs'],y,self.move,self.limit)
        return [y]

def initialize(net,par):
    global policy,controls
    torch.set_num_threads(1);link.initialize(net,{})
    policy=Intervention(link.engine);link.engine=policy;controls=par

def records(test,par,a,rng):
    policy.point(0,None,0.)
    limit=float(par[KEYS.index('ratecap')])
    raw=test.run(par);k0=measure(raw)
    watch=score_watch(raw['act'])
    active=(test.schedule[:,1]==0)&(np.arange(a.ticks)>=a.skip)
    active[a.ticks-a.after+1:]=False
    # Sample sensitive intervals more frequently without revealing
    # future motion, frame index or mechanical parameters to the actor.
    cand=np.flatnonzero(active)
    regular=(k0[:,1]<test.target*.54).astype(float)
    anticipation=np.maximum.reduce([np.roll(regular,-i)for i in range(7)])
    low=(k0[:,1]<test.target*.15).astype(float)
    stop=np.maximum.reduce([np.roll(low,-i)for i in range(9)])
    falling=np.maximum(0.,-k0[:,1]/.031).clip(0.,1.)
    early=np.clip((142.-np.arange(a.ticks))/110.,0.,1.)
    # Include long stalls and the four commands just before the stall.
    # Also include calm locomotion, where the second pass should be quiet.
    mean=np.convolve(k0[:,1],np.ones(12)/12.,mode='full')[11:]
    drag=np.clip(1.05-mean/test.target,0.,1.)
    catch=np.maximum.reduce([np.roll(falling,-i)for i in range(5)])
    upset=np.clip((np.abs(k0[:,2])-.068)/.24,0.,1.)
    prob=.11+.20*early+.46*anticipation+.31*regular+1.07*stop+.95*catch+.7*drag+.13*upset
    prob=prob*(.081+np.clip((watch-.215)/.21,0.,1.))
    score=prob[cand]
    count=min(len(cand),a.points)
    choose=np.sort(rng.choice(cand,count,replace=False,p=score/score.sum()))
    if count!=a.points:raise ValueError('insufficient accepted packets')
    r0=test.initial
    model=test.m
    d=copy.copy(r0[0]);prev=r0[1]
    groups=[None,*(a.amplitude*BASIS),*(-a.amplitude*BASIS)]
    rows=[];j=0
    for k,(hold,_)in enumerate(test.schedule):
        if k==choose[j]:
            test.initial=(copy.copy(d),prev,*r0[2:])
            test.offset=k;test.last=raw['obs'][k,41:].copy()
            s=slice(k,k+a.after);points=[]
            for move in groups:
                policy.point(a.width if move is not None else 0,move,limit)
                q=test.run(par,end=k+a.after)
                y=measure(q)
                if move is None:
                    for key in ('act','obs','cmd','tau'):
                        np.testing.assert_array_equal(q[key],raw[key][s],err_msg=key+':'+str(k))
                    np.testing.assert_array_equal(y,k0[s])
                points.append(y)
            rows.append(np.stack(points))
            j+=1
            if j==count:break
        cmd=raw['cmd'][k]
        if hold:sdk.step(model,d,prev,int(hold))
        sdk.step(model,d,cmd,20-int(hold))
        prev=cmd
    if j!=count:raise ValueError('missing packets')
    result=np.stack(rows)
    if not np.isfinite(result).all():raise ValueError('bad simulated response')
    return dict(index=choose,h=result,watch=watch[choose],obs=raw['obs'][choose],
                act=raw['act'][choose],profile=k0,schedule=test.schedule,basis=BASIS)

def task(args):
    a,folder,seed,name,case,idx=args
    test=Packets(case,a.command,a.ticks)
    try:
        r=records(test,controls,a,np.random.default_rng(a.seed+idx*65537))
    finally:test.close()
    f=folder/f'{seed}-{name}.npz'
    np.savez_compressed(f,**r)
    return dict(seed=seed,name=name,shape=case['physics']['wheel_shape'],
                timing=case['timing'],file=f.name,digest=sha(f),
                points=len(r['index']),on=float((r['watch']>.38).mean()))

def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    if not 0<a.width<=4 or not 7<=a.after<=24 or a.ticks>750:raise ValueError('probe horizon')
    net=engine_for(a)
    n,j=a.parent.split(':')
    src=P/('stage'+n[:3])/(n+'.json')
    par=matrix(read(src))[int(j)]
    folder=P/'stage936'/a.name
    folder.mkdir(parents=True,exist_ok=False)
    todo=[]
    for seed in a.load:
        for name,case in build_cases(seed).items():
            if a.subset and name not in a.subset:continue
            todo.append((a,folder,seed,name,case,len(todo)))
    for seed in a.ordinary:
        for name,case in suite.scenarios(30,seed).items():
            if a.subset and name not in a.subset:continue
            if not name.startswith('mix_')and seed!=a.ordinary[0]:continue
            todo.append((a,folder,seed,name,case,len(todo)))
    assert todo
    np.random.default_rng(a.seed).shuffle(todo)
    save(folder/'plan.json',dict(args=vars(a),samples=len(todo),engine=sha(net/'model.so'),
              source=sha(src),script=sha(Path(__file__)),packet=sha(P/'timed705.py'),
              grid=sha(P/'load740.py'),support=sha(P/'seat270.py')))
    rows=[]
    with mp.get_context('fork').Pool(a.workers,initializer=initialize,initargs=(net,par))as pool:
        for j,q in enumerate(pool.imap_unordered(task,todo)):
            rows.append(q)
            if not j%3 or j+1==len(todo):
                print(j+1,'/',len(todo),q['file'],'active',round(q['on'],3),'elapsed',round(time.monotonic()-tic,1),flush=True)
    save(folder/'results.json',sorted(rows,key=lambda x:x['file']))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='905a');p.add_argument('--verified',required=True)
    p.add_argument('--audit',default='905g')
    p.add_argument('--parent',required=True)
    p.add_argument('--command',type=float,required=True,choices=[.025,.05])
    p.add_argument('--ticks',type=int,default=370);p.add_argument('--skip',type=int,default=14)
    p.add_argument('--amplitude',type=int,choices=[1,2],default=1)
    p.add_argument('--width',type=int,default=3);p.add_argument('--after',type=int,default=12)
    p.add_argument('--points',type=int,default=28);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=804311)
    p.add_argument('--load',nargs='*',type=int,default=[105773,826119,410233,216683,807731,246371,722611])
    p.add_argument('--ordinary',nargs='*',type=int,default=[899071,37103,992811,1195589,398671])
    p.add_argument('--subset',nargs='+')
    main(p.parse_args())
