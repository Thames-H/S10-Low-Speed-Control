"""Fit the traveling phase from identical moving states.

Pre-roll the exported controller, then clone the full MuJoCo integration state
and the last 57 numbers including the policy's action memory. The command,
history and motor delay remain intact. These warm starts are training data.
All evaluation starts from rest again with the independently exported actor.
"""
import argparse,copy
from pathlib import Path
import numpy as np
import torch,time
from . import lateral411 as lat,reshape463 as scenarios,learn496 as spectral
from .learn499 import KEYS,save,sha,Pool,window,good,root
from .learn571 import matched
from .learn536 import suggest

def warm(start,session,k):
    init,noises,ref=start
    sim=init.batch([0],1)
    sim.obs[:,7]=.05
    for i in range(k):
        act=session.run(None,{'obs':sim.obs+noises[i:i+1]})[0]
        row=sim.step(act)
        if row[0,46]or not np.isfinite(row).all():raise ValueError('invalid warm state')
    out=copy.copy(init)
    out.starts=[copy.copy(sim.ds[0])]
    out.obs=sim.obs.copy()
    # Assert the first transition of the continuation is the same.
    fresh=out.batch([0],1)
    next_act=session.run(None,{'obs':sim.obs+noises[k:k+1]})[0]
    np.testing.assert_array_equal(sim.step(next_act),fresh.step(next_act))
    np.testing.assert_array_equal(sim.obs,fresh.obs)
    return out,noises[k:],ref[k:]

def parts(h,s):
    q=h[s:];x,y,w=[q[:,:,j]for j in range(3)]
    def rise(a):return good(a-a[0])
    def peak(a):return abs(a).max(0)
    def lag(a):return a.cumsum(0)*.02
    def spread(a):return a.std(0)
    def modes(a):return spectral.amplitudes(a)
    def more(a):return a-a[:1]
    t=len(q)**-.5
    error=y-.05
    delta=np.diff(y,axis=0)
    short=(lag(error)[6:]-lag(error)[:-6])/.12
    dv=q[:,:,9];gyro=np.hypot(q[:,:,6],q[:,:,7])
    ang=lag(w);pos=lag(x-y*(ang-.01*w))
    loads=(q[:,:,12:28].mean(0))**.5
    gross=root(loads.T)
    tf,tk,tw=[loads[:,i]for i in (5,6,7)]
    maxspeed=peak(y);floor=y.min(0)
    R=[
        np.vstack((modes(error)[[1,9]]/.00147,modes(error)[[3,11,5,13]]/.0025,
          modes(error)/.0032,t*error/.0024,t*delta/.0062,t*short/.0032,
          t*good(y-.071)/.0015,t*good(.031-y)/.0014,error.mean(0)/.0017,
          good(maxspeed-.076)/.004,good(.025-floor)/.0029)),
        np.vstack((modes(w)/.018,modes(x)/.008,t*w/.021,t*x/.008,t*pos/.00183,t*ang/.0058,
          t*more(pos)/.0024,t*more(ang)/.0048,x.mean(0)/.0017,w.mean(0)/.0039)),
        np.vstack((t*dv/.069,t*gyro/.064,t*more(dv)/.057,
          rise(root(dv))/.0018,rise(root(gyro))/.0016,rise(peak(dv))/.017)),
        np.vstack((rise(loads).T/.033,rise(gross)/.0094,rise(tw)/.00064,
          rise(tk)/.013,tw/.013,t*more(np.sqrt(q[:,:,19]))/.024))]
    slow=good(.025-floor);fast=good(maxspeed-.077)
    a=spread(y)*68460+root(error)*16938+root(delta)*5292+slow*5254+fast*7416
    a+=abs(error.mean(0))*17413+peak(short)*4663
    b=root(x)*4385+root(w)*2249+spread(pos)*10564+spread(ang)*3516
    b+=abs(w.mean(0))*4763+abs(x.mean(0))*7196+rise(peak(ang))*4816+rise(peak(pos))*9453
    c=root(dv)*5033+root(gyro)*4328+rise(root(dv))*13869+rise(root(gyro))*13913+rise(peak(dv))*292
    f=rise(loads).sum(1)*241+rise(tw)*34783+rise(gross)*3033+rise(tk)*1221+tw*10573
    slack=good(.019-floor)*14272+good(maxspeed-.084)*17836+good(peak(ang)-.019)*8267
    slack+=good(rise(root(dv))-.0021)*40273+good(rise(root(gyro))-.0035)*32951
    slack+=good(rise(tw)-.0013)*32599+good(rise(gross)-.012)*4028
    slack+=good(.004-h[:,:,1].min(0))*24075+good(abs(error.mean(0))-.001)*21462
    result=np.stack([spread(y),root(delta),peak(short),floor,maxspeed,peak(pos),peak(ang),
                     root(dv),root(gyro),gross,tf,tk,tw,y.mean(0),root(w)],1)
    return R,a+b+c+f+slack,result

def residual(h,burn):
    u=parts(h[:,::2],burn);v=parts(h[:,1::2],burn)
    d=h.shape[1]
    return ([np.stack([x,y],2).reshape(-1,d)for x,y in zip(u[0],v[0])],
            np.stack([u[1],v[1]],1).reshape(d),
            np.stack([u[2],v[2]],1).reshape(d,-1))

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);lat.context=scenarios.world
    tic=time.monotonic();rng=np.random.default_rng(a.seed)
    out=Path('experiments/stage593')/a.name
    out.mkdir(parents=True,exist_ok=False)
    pool=Pool(a.source);base=parent=pool.base
    spectral.frequency=float(base[KEYS.index('freq')])
    profile=spectral.profile(a)
    use=dict(slide=(2,4,6),turn=(1,3,5),spread=(1,2),reach=(1,2),
             diagonal=(1,3),heave=(2,4),pitch=(1,3),roll=(2,4),
             together=(2,4),twist=(1,3),fold=(1,3),height=(2,4),tilt=(2,4))
    if a.focus:use={k:v for k,v in use.items()if k in ['slide','together','turn','twist','heave','height','fold','roll']}
    table={k:v for k,v in profile.items()if int(k[-1])in use.get(k.split('_')[1],())}
    idx=[KEYS.index(k)for k in table];span=np.array(list(table.values()))
    d=len(idx);first=4+2*d;n=first+36
    if d%2:raise ValueError(d)
    lo=pool.lo[idx];hi=pool.hi[idx]
    penalty=np.array([.92+.041*int(k[-1])**2 for k in table])
    spec=dict(source=str(a.source),sha=sha(a.source),policy=str(a.policy),policy_sha=sha(a.policy),
              table=table,frequency=spectral.frequency,groups=a.groups,gens=a.gens,ticks=a.ticks,
              burn=a.burn,seed=a.seed,radius=a.radius,controller=sha(Path('s10/control.py')),
              script=sha(Path(__file__)))
    save(out/'plan.json',spec)
    print(a.name,d,n,a.groups,flush=True)
    actor=lat.b.policy_session(a.policy)
    worlds={}
    for labels in a.groups:
        for v in labels.split(','):
            if v not in worlds:
                name,k=v.split('@');k=int(k)
                worlds[v]=warm(lat.load_world(name,k+a.ticks),actor,k)
    driver=lat.make_dynamic(n)
    moves=rng.normal(size=(18,d))*.026
    for g in range(a.gens):
        labels=a.groups[g%len(a.groups)].split(',')
        amp=a.radius*(1.-.48*g/a.gens)*[.76,1.41,.52,1.04,1.65][g%5]
        order=rng.permutation(d)
        step=amp*np.eye(d)[order]
        sample=np.repeat(parent[None],n,axis=0)
        center=parent[idx].astype('d');sample[:2]=base
        sample[4:,idx]=np.clip(center+span*np.vstack([step,-step,np.repeat(moves,2,axis=0)]),lo,hi)
        obs=[];scores=[];vals=[]
        for label in labels:
            h=window(driver,worlds[label],sample,a.workers)
            r,c,b=residual(h,a.burn)
            obs.append(r);scores.append(c);vals.append(b)
        values=np.stack(vals);score=np.stack(scores)
        z=score-score[:,np.arange(n)%2]
        reg=(((sample[:,idx]-base[idx])/span)**2*penalty).sum(1)
        cost=z.mean(0)+.58*z.max(0)+.18*z[0]+.79*reg
        if not np.isfinite(cost).all():raise ValueError('bad proposal')
        pairs=np.r_[2,first:n:2]
        joint=.5*(cost[pairs]+cost[pairs+1])+.23*abs(cost[pairs]-cost[pairs+1])
        best=int(pairs[np.argmin(joint)])
        blocks=[matched(np.vstack(m),d)/np.sqrt(len(m))for m in zip(*obs)]
        delta=(center-base[idx])/span
        steps=suggest(blocks,amp,d,delta[order],penalty[order],np.zeros(d))
        keep=[0,1,2,4,6,7,8,9,12,13,15,18,19,20,24,25,30,31]
        if g%2:keep=[1,2,3,5,6,8,10,11,13,14,17,18,21,24,26,28,31,32]
        offset=(center-sample[best,idx])/span
        increments=steps[keep][:,np.argsort(order)]
        levels=np.array([.65,.82,.47,.54,.32,.47,.38,.81,.35,.84,.46,.32,.16,.57,.81,.93,.56,1.])[:,None]
        moves=increments*levels+offset
        moves[-2]=.59*offset
        moves[-1]=-.38*offset if best!=2 else moves[-1]
        parent=sample[best].copy()
        for j in dict.fromkeys([*pairs[np.argsort(joint)[:4]],np.argmin(cost+values[:,:,0].mean(0)*28439)]):
            pool.add(sample[j],round=g,row=int(j))
        np.savez_compressed(out/f'round-{g:03}.npz',cost=cost,domains=score,measures=values,
                              key_values=sample[:,idx],choice=best)
        print(g,labels,best,round(joint.min(),2),values[:,best:best+2].mean((0,1)).round(5).tolist(),
             'sec',round(time.monotonic()-tic,1),flush=True)
    pool.store(out.parent/(a.name+'.json'),plan=spec)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--source',type=Path,required=True)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--groups',nargs='+',default=['flat@296,seat8@336','flat@275,seat0@304','flat@333,seat4@286'])
    p.add_argument('--seed',type=int,default=5510217)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--gens',type=int,default=41)
    p.add_argument('--focus',action='store_true')
    p.add_argument('--radius',type=float,default=.283)
    p.add_argument('--ticks',type=int,default=188);p.add_argument('--burn',type=int,default=41)
    a=p.parse_args();a.kind='all';a.modes=6
    if a.burn<18 or a.ticks-a.burn<110:raise ValueError(a)
    main(a)
