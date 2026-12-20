"""Fit exchange splines in the MuJoCo loop using paired central differences.

The vectorized CPU inference path can round floating point matrix products
slightly differently in even and odd rows. Use matching locations for the
two signs, remove their own baseline before estimating curvature, then
validate each proposed step at both offsets. Exported models are evaluated
again as a single unbatched policy.
"""
import argparse,time,numpy as np,torch
from pathlib import Path
from . import lateral411 as lat,reshape463 as fit
from .learn499 import KEYS,save,sha,Pool,window,good
from .learn512 import suggest
from .learn567 import costs
from s10.control import EXCHANGE_KNOTS
SCALES=dict(shift=.00432,twist=.00286,spread=.00261,roll=.0043,
            diagonal=.00486,front=.0037,heave=.0028,rate=.015)

def matched(z,d):
    if d%2 or z.shape[1]<4+2*d:raise ValueError('expected even feature count')
    parent=z[:,2:4]
    y=parent.mean(1,keepdims=True)
    shift=y-parent[:,np.arange(d)%2]
    return np.hstack([z[:,:1],y,z[:,4:4+d]+shift,z[:,4+d:4+2*d]+shift])

def evaluate(driver,start,q,label,workers,skip):
    h=window(driver,start,q,workers)
    def one(k):return costs(h[:,k::2],label=='flat',skip)
    left,right=one(0),one(1)
    def combine(x,y):
        assert x.shape==y.shape
        return np.stack([x,y],axis=2).reshape(len(x),-1)
    return ([combine(x,y) for x,y in zip(left[0],right[0])],
        np.stack([left[1],right[1]],1).reshape(-1),np.stack([left[2],right[2]],1).reshape(len(q),-1))

def optimize(a,table,folder):
    torch.set_num_threads(1);lat.context=fit.world
    tic=time.monotonic()
    rng=np.random.default_rng(a.seed)
    dest=Path('experiments')/folder/a.name
    dest.mkdir(exist_ok=False,parents=True)
    p=Pool(a.source);parent=ref=p.base
    scales=np.array(list(table.values()))
    index=[KEYS.index(k)for k in table]
    d=len(index);first=4+2*d;n=first+36
    if d%2 or d==0:raise ValueError(d)
    lo,hi=p.lo[index],p.hi[index]
    spec=dict(source=str(a.source),source_sha=sha(a.source),script=sha(Path(__file__)),
        control=sha(Path('s10/control.py')),table=table,seed=a.seed,radius=a.radius,
        skip=a.skip,ticks=a.ticks,gens=a.gens,scenes=a.scenes,n=n)
    save(dest/'plan.json',spec)
    print(a.name,d,n,flush=True)
    driver=lat.make_dynamic(n)
    starts=[lat.load_world(k,a.ticks)for k in a.scenes]
    moves=rng.normal(size=(18,d))*.024
    for g in range(a.gens):
        x=parent[index].astype('d')
        amp=a.radius*(1.-.54*g/a.gens)*[.82,1.22,.69,.47,1.32][g%5]
        order=rng.permutation(d)
        perturb=amp*np.eye(d)[order]
        q=np.repeat(parent[None],n,axis=0)
        q[:2]=ref
        q[4:,index]=np.clip(x+scales*np.vstack((perturb,-perturb,np.repeat(moves,2,axis=0))),lo,hi)
        obs=[];scores=[];measures=[]
        for label,start in zip(a.scenes,starts):
            parts,u,v=evaluate(driver,start,q,label,a.workers,a.skip)
            obs.append(parts);scores.append(u);measures.append(v)
        mats=[matched(np.vstack(v),d)/np.sqrt(len(starts)) for v in zip(*obs)]
        stats=np.stack(measures);values=np.stack(scores)
        loss=values-values[:,np.arange(n)%2]
        worst=stats[:,:,11].min(0)
        cost=loss.mean(0)+loss.max(0)*.47+loss[0]*.63+good(.01-worst)*17058
        cost+=good(stats[:,:,15].max(0)-.089)*3832+good(.031-stats[:,:,17].min(0))*5833
        cost+=good(stats[:,:,16].max(0)-.075)*3024
        cost+=np.sum(((q[:,index]-ref[index])/scales)**2,axis=1)*1.12
        if not np.isfinite(cost).all():raise ValueError(g)
        paired=np.r_[2,first:n:2]
        both=cost[paired]*.5+cost[paired+1]*.5+abs(cost[paired]-cost[paired+1])*.28
        j=int(paired[np.argmin(both)])
        choice=suggest(mats,amp,d,((x-ref[index])/scales)[order],np.ones(d),
                         ((x-q[j,index])/scales)[order])
        keep=np.array([0,1,2,4,6,7,8,9,12,13,15,18,19,20,24,25,30,31])
        if g%2:keep=np.array([1,2,3,5,6,8,10,11,13,14,17,18,21,24,26,28,31,32])
        moves=choice[keep][:,np.argsort(order)]
        parent=q[j].copy()
        for r in dict.fromkeys([*paired[np.argsort(both)[:4]],4+np.argmin(cost[4:]),
                paired[np.argmax(np.minimum(worst[paired],worst[paired+1]))]]):
            p.add(q[r],round=g,row=int(r))
        np.savez_compressed(dest/f'round-{g:03}.npz',cost=cost,stats=stats,columns=q[:,index],winner=j,order=order)
        print(g,j,round(both.min(),2),'min_y',stats[:,j:j+2,11].min(1).round(5).tolist(),
              'peak',stats[:,j:j+2,15].max(1).round(5).tolist(),'sec',round(time.monotonic()-tic,1),flush=True)
    p.store(dest.parent/(a.name+'.json'),plan=spec)

def arguments():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--fields',nargs='+',choices=list(SCALES),default=list(SCALES)[:6])
    p.add_argument('--knots',nargs='+',type=int,default=list(range(1,23)))
    p.add_argument('--scenes',nargs='+',default=['flat','seat0','seat4','seat8'])
    p.add_argument('--radius',type=float,default=.164);p.add_argument('--seed',type=int,default=5710531)
    p.add_argument('--skip',type=int,default=60);p.add_argument('--ticks',type=int,default=158)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--gens',type=int,default=26)
    return p

@torch.no_grad()
def main(a):
    if min(a.knots)<0 or max(a.knots)>=EXCHANGE_KNOTS or a.skip<1 or a.ticks-a.skip<51:raise ValueError(a)
    table={f'exchange_{k}_{j:02d}':SCALES[k] for k in a.fields for j in a.knots}
    optimize(a,table,'stage571')
if __name__=='__main__':main(arguments().parse_args())
