"""Rebalance the sidestep under sustained load and lateral COM offsets.

Matched left and right load shifts receive identical commands and timing.
No policy access to the sampled mechanical parameters is required.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time
import numpy as np,torch
from .learn499 import good,root,sha,KEYS,save
from .fine638 import starting
from .sweep722 import engine_for
from . import grip708 as grip
from .harmonic729 import route
from .balance727 import losses as prior

from .tilt739 import coordinates,losses

def build_cases(seed):
    """Span front/back wheel friction and both signs of lateral COM offset."""
    bank=grip.suite.scenarios(30,seed)
    local={}
    for j in range(12):
        src=bank[f'mix_{(5*j+4)%30:03d}']
        # Use distinct packet schedules with a paired dynamics grid. Keep
        # contacts, warmup and timing consistent within each mechanical pair.
        variant=('fixed','missed','stale','both','jitter','lost_pair')[j%6]
        delay=(0,4,8,3,7,2)[j%6]
        weight=[.58,1.08,1.32][(j//2)%3]
        key=seed+173*j
        for side,amount in [('right',-.009),('left',.009)]:
            physics={**src['physics'],'mass':weight,'com':amount,
                       'wheel_shape':('capsule' if j in (3,6,8,11) else 'cylinder')}
            name=f'{side}_{j:02d}'
            local[name]={**src,'seed':key,'timing':variant,'delay':delay,'physics':physics}
    return local

SEEDS=[741657,942651,131887]
def init(net,cmd,n,base,burn,seed):
    grip.init(net,cmd,n,base,burn,seed)
    grip.scenarios={str(j)+'/'+k:v for j in SEEDS for k,v in build_cases(j).items()}
    for s in [899071,37103,992811]:
        grip.scenarios.update({str(s)+'/'+k:v for k,v in grip.suite.scenarios(30,s).items()})

def batch(g,command):
    pair=g//2
    seed=SEEDS[(pair//4)%3]
    q=[5,3,4,8,1,7,11,9,6,10,2,0][pair%12]
    p='left' if g%2 else 'right'
    extra=SEEDS[(1+pair//4)%3]
    current=[f'{seed}/{side}_{q:02d}'for side in ('right','left')]
    current.append(f'{extra}/{p}_{(q+7)%12:02d}')
    current.append(['899071/mix_029','37103/mix_026','899071/mix_014'][g%3])
    current.append(['37103/mix_019','899071/mix_015','992811/mix_011'][(g//3)%3])
    return current

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage740')/a.name
    dest.mkdir(exist_ok=False,parents=True)
    pool,base=starting(a)
    ref={}
    if not a.reuse:raise ValueError('use a calibrated starting point')
    parent=base.copy()
    table,basis,weight=coordinates(a);indices=np.array([KEYS.index(k)for k in table])
    ranges=np.array(list(table.values()))
    on=min(base[KEYS.index('stability_onset')],base[KEYS.index('traction_onset')])*base[KEYS.index('entry')]*50.
    if a.burn>=on-1:raise ValueError('suffix reaches warm samples')
    if a.ticks<228 or not 0<a.burn<a.cut:raise ValueError('incorrect support')
    d=a.dims;first=2+2*d;n=first+15
    panels=[batch(g,a.command)for g in range(a.gens)]
    assert all(len(v)==5 for v in panels)
    spec=dict(panels=panels,mechanical_seeds=SEEDS,args={k:str(v) if isinstance(v,Path)else v for k,v in vars(a).items()},
        control=sha(Path('s10/control.py')),script=sha(Path(__file__)),columns=table)
    save(dest/'plan.json',spec)
    net=engine_for(a)
    if (a.command==.025)!=a.verified.endswith('b'):raise ValueError('target verification')
    a.focus=float(base[KEYS.index('freq')])
    if a.cut+80>a.ticks:raise ValueError('too few samples')
    print(a.name,n,'starts',panels[0],'sec',round(time.monotonic()-tic,1),flush=True)

    moves=np.zeros((15,len(table)))
    moves[:]=rng.standard_normal(moves.shape)*.0065
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(net,a.command,a.ticks,base,a.burn,a.physics))as jobs:
        for g in range(a.gens):
            amp=a.radius*(1.-.64*g/a.gens)*[.81,1.35,.53,.14,.69][g%5]
            subset=rng.choice(len(indices),d,replace=False,p=weight/weight.sum())
            rows=np.repeat(parent[None],n,axis=0)
            rows[0]=base
            delta=np.zeros((n,len(table)))
            delta[2:2+d]=basis[subset]*amp
            delta[2+d:first]=-delta[2:2+d]
            delta[first:]=moves
            rows[2:,indices]=np.clip(parent[indices].astype('d')+ranges*delta[2:],
                                        pool.lo[indices],pool.hi[indices])
            limits={'traction_motion':.282,'stability_floor':.302}
            for key,limit in limits.items():
                if key in table:
                    col=KEYS.index(key)
                    rows[2:,col]=np.maximum(rows[2:,col],limit)
            stats={s:np.empty((a.ticks,n,28),'f')for s in panels[g]}
            tasks=[(i,s,params)for i,params in enumerate(rows)for s in panels[g]]
            for i,k,h in jobs.imap_unordered(grip.replay,tasks):stats[k][:,i]=h
            blocks=[];values=[];summary=[]
            for key in panels[g]:
                r,c,m=losses(stats[key],a.cut,a.focus,a.penalty,ref.get(key),a.command)
                blocks.append(r);values.append(c-c[0]);summary.append(m)
            val=np.stack(values);metric=np.stack(summary)
            cost=val.mean(0)+.29*val.max(0)+.07*val[0]+good(metric[:,:,1].max(0)-.113)*1700
            cost+=.12*np.sort(val,axis=0)[-min(2,len(val)):].mean(0)
            cost+=np.sum(((rows[:,indices]-base[indices])/ranges)**2,1)*a.prior
            def penalty(z):return good(z-z[0])
            G=metric[:,:,9];B=metric[:,:,16];A=metric[:,:,0];K=metric[:,:,7]
            # Explicitly control the worst drift and backward travel of
            # the matched pair. Avoid shifting all of the error to one side.
            cost+=penalty(G[:2].max(0))*132135+penalty(A[:2].max(0))*38471
            cost+=penalty(K[:2].max(0))*133254+penalty(B[:2].max(0))*1958
            if not np.isfinite(cost).all():raise ValueError('bad proposal')
            j=int(np.argmin(cost))
            # A rejected center can fall back to row zero.
            blocks=[np.vstack(b)/np.sqrt(len(b)) for b in zip(*blocks)]
            med=(parent[indices]-base[indices])/ranges
            candidates=route(blocks,amp,basis[subset],med)
            level=np.array([.91,.53,.39,1.12,.87,.44,.28,.64,.71,.48,.31,.98])
            if g%3==1:level=level[::-1]
            if g%3==2:level=np.roll(level,4)*1.38
            if g%5==1:level*=.32
            if g%7==0:level*=.14
            step=candidates*level[:,None]
            shift=(parent[indices]-rows[j,indices])/ranges
            moves[:12]=step+shift
            moves[-3]=-.68*shift
            moves[-2]=.31*shift
            if j==1:
                topn=2+np.argsort(cost[2:first])[:3]
                moves[-3]=delta[topn].sum(0)*.49
                moves[-2]=delta[topn[1]]*.33
            next_step=2+np.argmin(cost[2:first])
            moves[-1]=delta[next_step]*.69
            parent=rows[j].copy()
            for k in dict.fromkeys([*np.argsort(cost)[:5],np.argmin(metric[:,:,1].max(0)),np.argmin(metric[0,:,1])]):
                pool.add(rows[k],round=g,row=int(k))
            np.savez_compressed(dest/f'round-{g:03d}.npz',cost=cost,scores=val,metrics=metric,
                 values=rows[:,indices],subset=subset,winner=j)
            print(g,j,round(cost[j]-cost[0],2),'yaw',np.rad2deg(metric[:,j,0]).round(3).tolist(),
                'vx',metric[:,j,15].round(5).tolist(),'reversals',metric[:,j,-2].round(5).tolist(),'sd',metric[:,j,-1].round(6).tolist(),'hot',np.round(metric[:,j,9:12].max(0),5).tolist(),
                'sec',round(time.monotonic()-tic,1),flush=True)
    pool.store(dest.parent/(a.name+'.json'),plan=spec)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='720a')
    p.add_argument('--verified',required=True)
    p.add_argument('--mode',default='all',choices=['all','feet'])
    p.add_argument('--command',type=float,choices=[.025,.05],default=.05)
    p.add_argument('--audit',default='720g')
    p.add_argument('--parent',default='701a:4')
    p.add_argument('--source',type=Path,default=Path('experiments/s554b.json'))
    p.add_argument('--workers',type=int,default=5);p.add_argument('--ticks',type=int,default=349)
    p.add_argument('--gens',type=int,default=27);p.add_argument('--seed',type=int,default=7087712)
    p.set_defaults(physics=SEEDS[0])
    p.add_argument('--dims',type=int,default=21)
    p.add_argument('--penalty',type=float,default=1.)
    p.add_argument('--prior',type=float,default=.169)
    p.add_argument('--radius',type=float,default=.283)
    p.add_argument('--burn',type=int,default=78)
    p.add_argument('--cut',type=int,default=132)
    p.add_argument('--reuse',action='store_true')
    main(p.parse_args())
