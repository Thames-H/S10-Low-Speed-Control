"""Fit leg and wheel support for variable resistance and packet timing.

Train on more than one set of mechanical parameters. Every round keeps
one difficult stop-and-go trial, and rotates through the two contact
families. Verify action-prefix reuse against a fresh cold start. Neither
contact shape nor time-varying delay is an input feature at deployment.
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

def init(net,cmd,n,base,burn,seed):
    grip.init(net,cmd,n,base,burn,seed)
    grip.scenarios={str(j)+'/'+k:v for j in SEEDS for k,v in grip.suite.scenarios(30,j).items()}

SEEDS=[899071,37103,992811,1195589]
def schedule(g,command):
    # The same sample is compared before and after an update. Rotate
    # a subset of environments only at a new identification round.
    j=(g//3)%4
    sets=[(899071,29),(37103,26),(899071,14),(992811,5)]
    if command<.03:sets=[(899071,11),(37103,3),(899071,23),(992811,15)]
    yield sets[j]
    yield SEEDS[(j+1)%4],3+4*((g//2+1)%7)
    yield SEEDS[(j+2)%4],3+4*((2*g+2)%7)
    yield SEEDS[(j+3)%4],[5,9,13,21,17,2,1,6,29,25,14][g%11]
    yield SEEDS[j],3+4*((g//4+4)%7) if command<.03 else [14,21,29,1,6,5,2,26,0][g%9]

def batch(g,command):
    a=list(dict.fromkeys(f'{seed}/mix_{i:03d}'for seed,i in schedule(g,command)))
    if len(a)<5:a.append(str(SEEDS[(g+1)%4])+'/missed')
    return a

def coordinates(a):
    table=grip.weights(a)
    basis,weight=grip.fourier_basis(a,table)
    gates=dict(traction_gain=.38,traction_load=.74,traction_span=.69,traction_tilt=.39,traction_window=.096,
               traction_ramp=.058,traction_motion=.08)
    if a.command>.03:
        gates.update(stability_load=.48,stability_span=.63,stability_strong=.22,
            stability_angle=.32,stability_cycle=.31,stability_period=.37,stability_turn=.29,
            stability_guide=.31,stability_flow=.36,stability_keep=.29,stability_soft=.21,
            stability_floor=.086,stability_width=.053)
    n=len(gates)
    w=np.eye(len(table)+n)
    w[:-n,:-n]=basis
    table.update(gates)
    return table,w,np.r_[weight,np.full(n,4.)]

def losses(history,cut,focus,penalty,ref,target):
    blocks,c,m=prior(history,cut,focus,penalty,ref,target)
    d=history.astype(float)
    h=d[cut:]
    y=h[:,:,1]
    gy=np.hypot(h[:,:,6],h[:,:,7])
    leg=h[:,:,9]
    theta=.02*np.cumsum(d[:,:,2],axis=0)
    def top(x):return abs(x).max(0)
    def roll(z,n):
        x=np.concatenate([np.zeros_like(z[:1]),z.cumsum(0)])
        return (x[n:]-x[:-n])/n
    low=target*.53
    v=roll(y,10)
    lag=good(low-v)
    x=roll(h[:,:,0],10)
    b=good(-y)
    curve=good(target*.29-y)
    gyro=roll(gy**2,11)**.5
    def rise(z,t=0.):return good(z-z[0]-t)
    def normal(z,s):return z/(s*np.sqrt(len(z)))
    blocks[0]=np.vstack((blocks[0],normal(b,.00039),normal(lag,.00061),normal(curve,.00054),
               normal(v-target,.00107),rise(-v.min(0),.001)/.0039))
    blocks[1]=np.vstack((blocks[1],normal(theta,.0056),normal(x,.00203),
               normal(roll(h[:,:,2],10),.018),rise(top(theta))/.0051))
    blocks[2]=np.vstack((blocks[2],normal(gy,.0083),normal(gyro,.0093),
               normal(leg,.016),rise(root(gy))/.0021,rise(root(leg))/.0025))
    c+=root(b)*130347+root(curve)*118882+root(lag)*158113+root(v-target)*39841
    c+=rise(-v.min(0),.001)*23423+rise(root(x),.00015)*107816
    c+=rise(top(theta),.00064)*51461+top(theta)*18274+root(theta)*11765
    c+=rise(root(gy),.00082)*34171+rise(root(leg),.0008)*23134
    return blocks,c,m

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage739')/a.name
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
