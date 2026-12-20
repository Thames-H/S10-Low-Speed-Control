"""Damped closed-loop identification for the first two seconds of slow yaw.

Use a compact spline for the positive yaw onset, leaving the other two
vectors and the SDK observation layout untouched. Compare positive and
negative changes in the same reset to estimate local sensitivities. Rank
steps by actual delayed, closed-loop trials at all specified starts.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time,json
import torch,numpy as np
from .turnPacketB03 import (calibrated,CFG,ENG,REF,suite,load_params,TurnPackets,
                    link,save,sha,KEYS,CONFIG,P,read)
from .rotateB03 import world,draw
from .grip708 import measure
TARGET=.05
from s10.control import PIVOT_CHANNELS,PIVOT_GRID

def init(meta,n):
    global frames,sims
    torch.set_num_threads(1);link.initialize(ENG/'b03a',{})
    frames=n;sims={}
    for name,c in meta.items():
        if name.startswith('stand'):sims[name]=world(c,n)
        else:sims[name]=TurnPackets(c,.05,n)

def simulate(name,p,n):
    sim=sims[name]
    if isinstance(sim,TurnPackets):return measure(sim.run(p,end=n))
    plant,normal,noise=sim
    plant.reset();plant.obs[0,8]=.05
    h=np.empty((n,28),'f')
    for i in range(n):
        y=link.engine.run(None,dict(obs=plant.obs+noise[i],par=p[None]))[0]
        z=plant.step(y)
        if z[0,46]:raise ValueError('physics alert')
        h[i]=z[0,:28]
        if normal is not None:h[i,3]=normal@plant.ds[0].qpos[:3]
    return h
def task(job):
    k,p,names,n=job
    return k,np.stack([simulate(name,p,n)for name in names])
def run(pool,bank,tags,n):
    jobs=[(i,p,tags,n)for i,p in enumerate(bank)]
    out=pool.imap_unordered(task,jobs)
    x=np.array([r for _,r in sorted(out)],float)
    if not np.isfinite(x).all():raise ValueError('unsafe')
    return x
def block(x,scale,w=1.):
    z=x.reshape(len(x),-1)
    return z*np.sqrt(w/z.shape[1])/scale

def forward(x,n):
    s=np.concatenate([np.zeros_like(x[:,:,:1]),x.cumsum(2)],axis=2)
    return (s[:,:,n:]-s[:,:,:-n])/n

def parts(h):
    x,y,w=[h[:,:,:,i]for i in range(3)]
    yaw=w.cumsum(2)*.02
    d=((x+1j*y)*np.exp(1j*(yaw-.01*w))).cumsum(2)*.02
    motor=np.sqrt(np.maximum(0.,h[:,:,:,12:28]))
    legs=h[:,:,:,9];g=np.linalg.norm(h[:,:,:,6:8],axis=-1)
    return x,y,w,d,yaw,motor,legs,g

def fit_matrix(h):
    x,y,w,d,yaw,motor,legs,g=parts(h)
    demand=TARGET*np.arange(1,w.shape[2]+1)*.02
    extra=lambda u:np.maximum(0.,u)
    hi=.162
    blocks=[block(w-TARGET,.06),block(forward(w,10)-TARGET,.036),
        block(extra(.023-forward(w,10)),.012),block(extra(.009-forward(w,5)),.016),
        block(extra(-w),.025),block(np.diff(w,axis=-1),.038),
        block(yaw-demand,.016),block(forward(x,8),.026),block(forward(y,8),.026),
        block(x,.035),block(y,.041),block(d.real,.014),block(d.imag,.014),
        block(legs,.096),block(g,.12),block(motor,2.23),
        block(motor[:,:,:,7],hi),block(motor[:,:,:,12],2.6),
        block(extra(legs-.158),.086),block(h[:,:,:,10],12.),
        block(extra(abs(d)-.022),.0075),block(extra(abs(d.real)-.012),.0078),
        block(extra(.036-forward(w,min(33,w.shape[2]))),.014)]
    early=w[:,:,:32]
    blocks.extend([
        block(early-TARGET,.039),block(forward(early,10)-TARGET,.026),
        block(extra(.028-forward(early,10)),.009),block(extra(.016-forward(early,5)),.014),
        block(extra(.008-early),.020),block(yaw[:,:,:32]-demand[:32],.008),
        block(d.imag[:,:,:32],.009),block(d.real[:,:,:32],.009),
        block(motor[:,:,:,0],2.04),block(motor[:,:,:,8],1.45),
        block(motor[:,:,:,4],1.66),block(extra(motor-5.8),.72)])
    return np.concatenate(blocks,axis=1)

def metrics(h):
    x,y,w,d,yaw,m,legs,g=parts(h)
    def hi(x):return x.max((1,2))
    def lo(x):return x.min((1,2))
    def rms(x):return np.sqrt((x*x).mean((1,2)))
    highest=np.maximum.accumulate(np.maximum(0.,yaw),axis=2)
    motor=rms(m)
    post=min(120,w.shape[2]-21)
    return dict(speed=w.mean((1,2)),min_tick=lo(w),weak=lo(forward(w,10)),
        one=lo(forward(w,50)),retreat=hi(highest-yaw),turn=hi(abs(d)),dx=hi(abs(d.real)),
        dy=hi(abs(d.imag)),end=np.max(abs(d[:,:,-1]),axis=1),gyro=rms(g),dv=rms(legs),
        ripple=rms(w-TARGET),late=rms(w[:,:,post:]-TARGET),xy=rms(np.hypot(x,y)),
        lag=hi(abs(yaw-TARGET*np.arange(1,w.shape[2]+1)*.02)),fr=motor[:,7],
        hr=motor[:,12],fl=motor[:,0],rms=rms(m).mean(1),peak=hi(h[:,:,:,10]),
        tilt=hi(np.hypot(h[:,:,:,4],h[:,:,:,5])),height=lo(h[:,:,:,3]))

def score(h,a):
    q=metrics(h)
    v=np.zeros(len(h));over=lambda x:np.maximum(0.,x)
    w=dict(speed=(.05,.004,1.05),weak=(.024,.009,3.3),one=(.041,.007,1.85),
       min_tick=(.001,.035,1.55),retreat=(0.,.0028,4.2),
       turn=(0.,.008,2.4),dx=(0.,.007,.85),dy=(0.,.008,.92),end=(0.,.011,.86),
       gyro=(0.,.033,1.),dv=(0.,.034,1.27),ripple=(0.,.015,1.53),late=(0.,.02,.57),
       xy=(0.,.019,1.4),lag=(0.,.0065,1.),fr=(0.,.054,2.),hr=(0.,1.2,.72),
       fl=(0.,1.4,.44),rms=(0.,.65,1.),peak=(0.,8.,.46))
    for k,(goal,scale,alpha)in w.items():
        r=q[k]
        err=abs(r-goal) if k=='speed'else over(goal-r)if k in ('weak','one','min_tick')else r
        v+=alpha*err/scale
    # The first row is always the published pure yaw vector.
    for k,dz,scale in [('turn',0.,.0018),('gyro',.0008,.0017),('dv',.001,.0022),
          ('fr',.0003,.002),('fl',.019,.053),('hr',.013,.053),
          ('ripple',.00043,.0023),('late',.001,.003),('tilt',.001,.005),
          ('peak',.04,.61),('xy',.0005,.002)]:
        v+=a.protect*over((q[k]-q[k][0]-dz)/scale)
    early=h[:,:,:36,2]
    early_mean=forward(early,10)
    v+=over(.024-early_mean.min((1,2)))/.003
    v+=np.max(over(.046-early.mean(2)),1)/.011
    v+=np.max(over(-early.min(2)),1)/.022
    v+=over((.013-q['one'])/.003)**2*6.+over(abs(q['speed']-.05)-.009)*315.
    v+=1.e5*((q['tilt']>.42)|(q['height']<.31)|(q['one']<=0.))
    return v,q

def design(a):
    table={};cases=suite.scenarios(0,899071)
    for name in a.cases:table[name]=None if name=='stand'else cases[name]
    for c in draw(a.seed,1,20)[:a.random]:table['stand_'+c['label']]=c
    return table

def train(a):
    torch.set_num_threads(1)
    meta=calibrated();since=time.monotonic();rng=np.random.default_rng(a.seed)
    folder=P/'stagea77'/a.name
    folder.mkdir(parents=True,exist_ok=False)
    base=load_params(CFG)[2].numpy()
    orig=base.copy()
    parent={}
    if a.parent:
        name,row=a.parent.split(':')
        src=P/('stagea53' if name.startswith('a53') else 'stagea77')/name/'accepted.json'
        vals=read(src)[int(row)]['values']
        if len(vals) not in (len(base),len(base)-PIVOT_GRID*len(PIVOT_CHANNELS)):
            raise ValueError('parent mismatch')
        base[:len(vals)]=vals
        parent[name]=sha(src)
    if not 0<=a.knots[0]<=a.knots[1]<PIVOT_GRID:raise ValueError('knots')
    features={f'yaw_curve_{name}_{i:02d}':1. for name in a.channels
              for i in range(a.knots[0],a.knots[1]+1)}
    axes=np.array([KEYS.index(k)for k in features])
    params=np.array(list(features.values()))
    low,high=np.array([CONFIG[k][:2]for k in features]).T
    def pack(diff):
        vals=np.repeat(base[None],len(diff),axis=0)
        vals[:,axes]=np.clip(base[axes]+diff*params,low,high)
        return vals
    start=np.zeros(len(axes));x=start.copy()
    trials=design(a);names=list(trials)
    save(folder/'plan.json',dict(inputs=meta,parent=parent,settings=vars(a),probes=features,trials=trials,code=sha(Path(__file__))))
    globalbest=np.inf
    history=[];stall=0
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(trials,a.ticks))as pool:
        for g in range(a.gens):
            labs=[names[g%len(names)],names[(g+len(names)//2)%len(names)]]
            chosen=np.sort(rng.choice(len(x),min(a.per,len(x)),replace=False))
            eps=a.step*[1.,.53,1.55,.38][g%4]
            span=np.eye(len(x))[chosen]*eps
            bank=pack(np.r_[x[None],x+span,x-span])
            n=min(a.ticks,[55,78,99,63,121,88][g%6])
            z=run(pool,bank,labs,n)
            values=fit_matrix(z)
            jac=(values[1:len(chosen)+1]-values[1+len(chosen):])/(2.*eps)
            A=jac@jac.T;b=-jac@values[0]
            proposals=[start,x.copy()]
            for ridge in (.006,.054,.23,1.56,6.8):
                raw=np.linalg.solve(A+np.eye(len(jac))*(.02+ridge*np.trace(A)/len(jac)),b)
                scale=max(1.,np.max(abs(raw))/a.radius)
                for step in [.22,.65,1.,1.63]:
                    delta=x.copy();delta[chosen]+=step*raw/scale
                    proposals.append(delta)
            if stall:
                # Probe smooth, local changes over two to four adjacent knots.
                for j in range(min(12,stall*3)):
                    dz=np.zeros(len(x))
                    w=(a.knots[1]-a.knots[0]+1)
                    for _ in range(2):
                        k=rng.integers(len(a.channels))*w
                        dz[k:k+w]+=rng.normal(0.,eps)*np.exp(-.5*((np.arange(w)-rng.integers(w))/1.3)**2)
                    proposals.extend([x+dz,x-dz])
            trials_x=np.clip(proposals,-2.,2.)
            pop=pack(trials_x);pop[0]=orig;h=run(pool,pop,names,a.ticks)
            v,q=score(h,a)
            # Keep the unmodified policy for paired scoring. A fixed
            # inherited parent always stays part of the trainable model.
            k=1+int(np.argmin(v[1:]))
            stall=stall+1 if k==1 else 0
            x=(pop[k,axes]-base[axes]).astype('d')/params
            if v[k]<globalbest:
                globalbest=float(v[k])
                history.append(dict(gen=g,loss=globalbest,values=pop[k].tolist(),
                       actual={key:float(z[k])for key,z in q.items()}))
            np.savez_compressed(folder/f'gen-{g:03d}.npz',index=chosen,b=b,A=A,
                  val=values[0],scores=v,candidates=trials_x,j=k,**q)
            print(g,k,len(history),round(v[k]-v[0],4),'speed min_tick weak one retreat turn xy dv gyro fr',
                 [round(q[key][k],5)for key in 'speed min_tick weak one retreat turn xy dv gyro fr'.split()],
                 round(time.monotonic()-since,2),flush=True)
    save(folder/'accepted.json',history)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('name')
    cli.add_argument('--workers',type=int,default=5);cli.add_argument('--ticks',type=int,default=186)
    cli.add_argument('--gens',type=int,default=36);cli.add_argument('--seed',type=int,default=470521)
    cli.add_argument('--step',type=float,default=.11);cli.add_argument('--radius',type=float,default=.63)
    cli.add_argument('--protect',type=float,default=.96);cli.add_argument('--per',type=int,default=32)
    cli.add_argument('--random',type=int,default=1)
    cli.add_argument('--cases',nargs='+',default=['stand','nominal','fixed4','fixed8'])
    cli.add_argument('--knots',nargs=2,type=int,default=[0,7])
    cli.add_argument('--channels',nargs='+',choices=PIVOT_CHANNELS,default=list(PIVOT_CHANNELS))
    cli.add_argument('--parent',default=None)
    train(cli.parse_args())
