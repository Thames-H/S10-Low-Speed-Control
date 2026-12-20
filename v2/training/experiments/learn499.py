"""Refine the first lateral support transfer under several actuator delays.

The entry law is shared by all conditions. Differentiate its measured
response locally in the full physics loop. Re-test all proposed updates
against all four starts; reject improvements that leave a lagged start
with a large reversal. Reserve longer runs for independent re-evaluation.
"""
from pathlib import Path
import argparse,time
import numpy as np
import torch
from . import lateral411 as lat,reshape463 as fit
from .learn475 import STEPS,ENTRY_KNOTS
from .learn476 import good,root,estimate
from .lateral411 import KEYS,CONFIG,sha,load_params,save
from .joint415 import Pool

def window(driver,world,params,workers):
    init,noise,stock=world
    n=len(params)
    sim=init.batch([0]*n,workers)
    p=torch.as_tensor(params,dtype=torch.float32)
    obs=torch.tensor([[0.,.05,0.]]).repeat(n,1)
    h=driver.rollout(sim,obs,p,len(noise),input_noise=np.repeat(noise[:,None],n,axis=1))
    if isinstance(h,torch.Tensor):h=h.numpy()
    if np.any(h[:,:,46]) or not np.isfinite(h).all():raise ValueError('invalid simulation')
    return h.astype('d')

def blocks(h,standing):
    n=len(h)
    x,y,v=h[:,:,0],h[:,:,1],h[:,:,2]
    u=np.arange(1,n+1)[:,None].astype(float)
    nominal=.05*(1.-np.exp(-u/1.44))
    low=.021*(1.-np.exp(-u/4.9))
    yaw=np.cumsum(v,axis=0)*.02
    px=np.cumsum(x-y*(yaw-.01*v),axis=0)*.02
    lag=(y-nominal).cumsum(axis=0)*.02
    q=1./np.sqrt(n)
    e=y-nominal
    err=np.diff(y,axis=0)
    radial=np.sqrt(h[:,:,6]**2+h[:,:,7]**2)
    rms=np.sqrt(h[:,:,12:28].mean((0,2)))
    w=np.sqrt(h[:,:,19].mean(0))
    hip=np.sqrt(h[:,:,17].mean(0))
    def back(z,j):
        return np.maximum(0.,z-j)
    def rise(z):return good(z-z[0])
    def span(x):return abs(x).max(0)
    groups=[
        np.vstack((q*e/.0098,q*err/.0184,q*lag/.0034,q*good(low-y)/.0036,
                q*good(.009-y[1:])/.00102,q*good(.002-y)/.00047,e.mean(0)/.0042)),
        np.vstack((q*x/.015,q*px/.0037,q*yaw/.0099,q*v/.073,px[-1]/.0064,yaw[-1]/.019)),
        np.vstack((q*h[:,:,6]/.087,q*h[:,:,7]/.077,q*h[:,:,9]/.124,
                  rise(root(radial))/.014,rise(root(h[:,:,9]))/.0066)),
        np.vstack((q*np.sqrt(h[:,:,19])/.0155,q*np.sqrt(h[:,:,17])/.463,
             rise(w)/.0031,rise(hip)/.047,rise(rms)/.042))]
    speed=root(e)*3894+root(err)*1530+span(lag)*3433+abs(e.mean(0))*6243
    minimum=y[1:].min(0)
    reverse=good(.007-minimum)*6616+good(.0015-y.min(0))*3148+good(-y).sum(0)*2978
    distance=(np.vstack([np.zeros_like(y[:1]),y.cumsum(0)]))
    speed+=good(.023-((distance[10:]-distance[:-10])*.1).min(0))*2007
    speed+=root(good(.018-y))*2365+root(good(y-.082))*652
    pose=span(px)*3297+span(yaw)*2149+root(v)*322
    pose+=rise(span(px))*3027+rise(span(yaw))*2914+root(x)*483
    ride=root(h[:,:,9])*496+root(radial)*516+rise(root(h[:,:,9]))*3826+rise(root(radial))*1426
    heat=w*1946+rise(w)*4284+rise(hip)*386+rise(rms)*415
    score=speed+reverse+ride+pose+heat
    stats=np.stack([y.min(0),np.sum(y<0,axis=0),y.mean(0),y.std(0),span(px),span(yaw),
            root(h[:,:,9]),root(radial),w,hip,rms],axis=1)
    if standing:score+=good(span(px)-.00354)*5668+good(span(yaw)-.0103)*5625
    return groups,score,stats

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);lat.context=fit.world
    dst=Path('experiments/stage499')/a.name
    dst.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    rng=np.random.default_rng(a.seed)
    bank=Pool(a.source)
    ref=parent=bank.base.copy()
    dct={f'begin_{field}_{j:02}':STEPS[field]for field in a.fields for j in a.knots}
    span=np.array(list(dct.values()))
    idx=[KEYS.index(k)for k in dct]
    lo,hi=np.array([CONFIG[k][:2]for k in dct]).T
    d=len(idx);n=27+2*d
    plan=dict(name=a.name,source=str(a.source),hash=sha(a.source),steps=a.gens,fields=a.fields,
          knots=a.knots,scales=dct,radius=a.radius,scenes=a.scenes,seed=a.seed,ticks=a.ticks,
          script=sha(Path(__file__)),controller=sha(Path('s10/control.py')))
    save(dst/'plan.json',plan)
    runner=lat.make_dynamic(n)
    worlds=[lat.load_world(scene,a.ticks)for scene in a.scenes]
    penalty=np.ones(d)
    moves=rng.normal(size=(25,d))*.033
    for g in range(a.gens):
        base=parent[idx].astype('d')
        scale=a.radius*(1.-.55*g/a.gens)*[.75,1.06,.84,.61,1.3][g%5]
        eye=scale*np.eye(d)
        params=np.repeat(parent[None],n,0)
        params[0]=ref
        params[2:,idx]=np.clip(base+span*np.vstack([eye,-eye,moves]),lo,hi)
        parts=[];scores=[];stats=[]
        for label,world in zip(a.scenes,worlds):
            h=window(runner,world,params,a.workers)
            m,c,row=blocks(h,label=='flat')
            parts.append(m);scores.append(c);stats.append(row)
        scores=np.array(scores);stats=np.array(stats)
        score=scores.mean(0)+.45*scores[0]+.42*scores.max(0)
        score+=good(.0049-stats[:,:,0].min(0))*6756+stats[:,:,1].sum(0)*13.
        score+=.82*np.sum(((params[:,idx]-ref[idx])/span)**2,axis=1)
        if not np.isfinite(score).all():raise ValueError('invalid stats')
        j=int(np.argmin(score[1:]))+1
        mats=[np.vstack(gp)/np.sqrt(len(parts))for gp in zip(*parts)]
        moves=estimate(mats,scale,d,(base-ref[idx])/span,penalty,(base-params[j,idx])/span)
        for k in range(0,len(moves),5):moves[k]*=.33
        parent=params[j].copy()
        for r in dict.fromkeys(list(np.argsort(score[1:])[:5]+1)+[int(np.argmax(stats[:,:,0].min(0)))]):
            bank.add(params[r],iteration=g,row=int(r))
        np.savez_compressed(dst/f'round-{g:03}.npz',values=params[:,idx],score=score,stats=stats,winner=j)
        print(g,j,round(score[j],2),stats[:,j,0].round(5).tolist(),stats[:,j,2].round(5).tolist(),
            'neg',int(stats[:,j,1].sum()),'seconds',round(time.monotonic()-start,1),flush=True)
    bank.store(dst.parent/(a.name+'.json'),plan=plan)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--source',type=Path,required=True)
    p.add_argument('--fields',nargs='+',choices=list(STEPS),default=['slide','heading','load','lean','press','front','roll'])
    p.add_argument('--knots',type=int,nargs='+',default=list(range(9)))
    p.add_argument('--scenes',nargs='+',default=['flat','seat0','seat4','seat8'])
    p.add_argument('--ticks',type=int,default=72);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seed',type=int,default=63924);p.add_argument('--gens',type=int,default=29)
    p.add_argument('--radius',type=float,default=.176)
    a=p.parse_args()
    if min(a.knots)<0 or max(a.knots)>=ENTRY_KNOTS or a.ticks<40 or a.scenes[0]!='flat':raise ValueError(a)
    main(a)
