"""Refine lateral speed smoothness without discarding fore-aft control.

The previous fit weights rapid fore-aft movement. This pass uses the
joint velocity spectrum and velocity integrated over exactly four nominal
strides, plus a lower bound on contact speed over short intervals.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time
import numpy as np,torch
from .learn499 import good,root,sha,KEYS,save
from .fine638 import starting
from .sway699 import (init,replay,weights,fourier_basis,engine_for,reference,
                     losses as first)

def losses(history,cut,focus,focus_penalty,ref,target):
    (speed,heading,motion,force),score,report=first(history,cut,focus,focus_penalty,ref,target)
    h=history[cut:].astype('d')
    x,y,w=h[:,:,0],h[:,:,1],h[:,:,2]
    step=round(4*50./focus)
    if step>=len(x):raise ValueError('insufficient time')
    def roll(v,n):
        u=np.cumsum(np.r_[np.zeros_like(v[:1]),v],axis=0)
        return (u[n:]-u[:-n])/n
    def rise(z):return good(z-z[0])
    def top(z):return abs(z).max(0)
    # Use integrated longitudinal movement in the initial body frame.
    theta=.02*np.cumsum(history[:,:,2].astype('d'),axis=0)[cut:]-.01*w
    along=x*np.cos(theta)-y*np.sin(theta)
    drift=roll(along,step)
    t=roll(y,step)-target
    ds=np.diff(y,axis=0);jerk=np.diff(ds,axis=0)
    floor=y.min(0);peak=y.max(0)
    slow=target<.03
    lim=.0053 if slow else .025
    high=.047 if slow else .073
    low=good(lim-y)
    high_err=good(y-high)
    less=good((.0023 if slow else .021)-y)
    c=len(y)**-.5;m=len(t)**-.5
    speed=np.vstack((1.11*speed,c*(y-target)/.00083,c*ds/.00144,
                    c*jerk/.00216,c*low/.00039,c*high_err/.00042,
                    c*less/.00021,m*t/.00064))
    heading=np.vstack((heading*.66,m*drift/.00087,m*roll(w,step)/.0023,
                       c*w/.022,top(drift)/.00182))
    gy=np.hypot(h[:,:,6],h[:,:,7])
    motion=np.vstack((motion*1.05,
                      c*np.diff(h[:,:,6],axis=0)/.022,c*np.diff(h[:,:,7],axis=0)/.021))
    shift=top(drift)
    short=roll(y,10).min(0)
    score+=root(y-target)*149377+root(ds)*59141+root(jerk)*18674
    score+=root(low)*46472+root(high_err)*48499+root(less)*112341
    score+=root(t)*36253+root(drift)*49358+shift*21967+rise(shift)*46620
    score+=good(floor[0]-floor-.0018)*40372+rise(peak)*19549
    score+=good(short[0]-short-.00059)*32946
    score+=rise(root(w))*41819+rise(root(gy))*38716+rise(root(h[:,:,9]))*46769
    score+=good(root(x)-root(x)[0]-.00034)*115943
    return [speed,heading,motion,force],score,report

def route(parts,amp,basis,offset):
    """Damped least squares for the velocity waveform under contact noise."""
    d=len(basis);raw=[]
    for b in parts:
        a=b[:,1];u=b[:,2:d+2];v=b[:,2+d:2+2*d]
        # Retain the sign of the measured deviation. Dampen columns that
        # move across contact modes in both directions.
        J=(u-v)*(.5/amp)
        jitter=(((u+v)*.5-a[:,None])/amp)**2
        raw.append((J.T@J,J.T@a,jitter.sum(0)))
    den=np.sum(basis**2,1)
    prior=basis@offset
    choices=[]
    for load in ((1.,.46,.52,.22),(1.,.19,.3,.15),(1.,1.24,.98,.74)):
        H,g,h=[sum(w*v[j] for w,v in zip(load,raw))for j in range(3)]
        for ridge,damp,cap,rate in ((.060,.71,1.59,1.),(.021,.22,2.53,.91),(.004,.021,2.86,.66),(.002,.001,1.33,.48)):
            delta=np.linalg.solve(H+np.diag(ridge*den+damp*h),-g-.23*ridge*prior)
            shift=delta@basis
            choices.append(shift*min(rate,cap/(abs(shift).max()+1.e-9)))
    return np.stack(choices)

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage702')/a.name
    dest.mkdir(exist_ok=False,parents=True)
    pool,base=starting(a)
    ref=reference(a)
    if not a.reuse:raise ValueError('use a calibrated starting point')
    parent=base.copy()
    table=weights(a);indices=np.array([KEYS.index(k)for k in table])
    ranges=np.array(list(table.values()))
    on=min(base[KEYS.index('forestep_onset')],base[KEYS.index('stride_onset')])*base[KEYS.index('entry')]*50.
    if a.burn>=on-1:raise ValueError('suffix reaches warm samples')
    if a.ticks<340:raise ValueError('incorrect support')
    d=a.dims;first=2+2*d;n=first+15
    spec=dict(args={k:str(v) if isinstance(v,Path)else v for k,v in vars(a).items()},
        control=sha(Path('s10/control.py')),script=sha(Path(__file__)),columns=table)
    save(dest/'plan.json',spec)
    net=engine_for(a)
    if (a.command==.025)!=a.verified.endswith('b'):raise ValueError('target verification')
    a.focus=float(base[KEYS.index('freq')])
    if a.cut+80>a.ticks:raise ValueError('too few samples')
    print(a.name,n,'starts',a.scenes,'sec',round(time.monotonic()-tic,1),flush=True)
    basis,weight=fourier_basis(a,table)
    weight*=np.array([1.86 if k.startswith('stride_')else .87 for k in table])
    velocity=np.zeros(len(table))
    moves=np.zeros((15,len(table)))
    moves[:]=rng.standard_normal(moves.shape)*.0065
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(net,a.command,a.ticks,base,a.burn))as jobs:
        for g in range(a.gens):
            amp=a.radius*(1.-.64*g/a.gens)*[.72,1.27,.35,.18,.43,.64,.098][g%7]
            subset=rng.choice(len(indices),d,replace=False,p=weight/weight.sum())
            rows=np.repeat(parent[None],n,axis=0)
            rows[0]=base
            delta=np.zeros((n,len(table)))
            delta[2:2+d]=basis[subset]*amp
            delta[2+d:first]=-delta[2:2+d]
            delta[first:]=moves
            rows[2:,indices]=np.clip(parent[indices].astype('d')+ranges*delta[2:],
                                        pool.lo[indices],pool.hi[indices])
            stats={s:np.empty((a.ticks,n,28),'f')for s in a.scenes}
            tasks=[(i,s,params)for i,params in enumerate(rows)for s in a.scenes]
            for i,k,h in jobs.imap_unordered(replay,tasks):stats[k][:,i]=h
            blocks=[];values=[];summary=[]
            for key in a.scenes:
                r,c,m=losses(stats[key],a.cut,a.focus,a.penalty,ref.get(key),a.command)
                blocks.append(r);values.append(c-c[0]);summary.append(m)
            val=np.stack(values);metric=np.stack(summary)
            cost=val.mean(0)+.31*val.max(0)+.25*val[0]+good(metric[:,:,1].max(0)-.083)*9890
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
            if g%3==2:level=np.roll(level,4)*1.27
            if g%5==1:level*=.22
            if g%7==0:level*=.091
            step=candidates*level[:,None]
            shift=(parent[indices]-rows[j,indices])/ranges
            moves[:12]=step+shift
            velocity=.71*velocity-shift
            moves[-3]=-.68*shift+.1*velocity
            moves[-2]=.31*shift
            if j==1:
                topn=2+np.argsort(cost[2:first])[:3]
                moves[-3]=delta[topn].sum(0)*.35
                moves[-2]=delta[topn[1]]*.27
                if g%3==0:
                    # Blend previous local solutions in coefficient space.
                    # No interpolated state or averaged actuator command.
                    closest=first+np.argsort(cost[first:])[:4]
                    moves[-2]=delta[closest].mean(0)*.49
            next_step=2+np.argmin(cost[2:first])
            moves[-1]=delta[next_step]*.69
            parent=rows[j].copy()
            for k in dict.fromkeys([*np.argsort(cost)[:5],np.argmin(metric[:,:,1].max(0)),np.argmin(metric[0,:,1])]):
                pool.add(rows[k],round=g,row=int(k))
            np.savez_compressed(dest/f'round-{g:03d}.npz',cost=cost,scores=val,metrics=metric,
                 values=rows[:,indices],subset=subset,winner=j)
            print(g,j,round(cost[j]-cost[0],2),'yaw',np.rad2deg(metric[:,j,0]).round(3).tolist(),
                'vx',metric[:,j,15].round(5).tolist(),'min',metric[:,j,-2].round(5).tolist(),'sd',metric[:,j,-1].round(6).tolist(),'hot',np.round(metric[1:,j,11:14].max(0),5).tolist(),
                'sec',round(time.monotonic()-tic,1),flush=True)
    pool.store(dest.parent/(a.name+'.json'),plan=spec)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='ort')
    p.add_argument('--verified')
    p.add_argument('--mode',default='fixed',choices=['flex','fixed','narrow','close'])
    p.add_argument('--command',type=float,choices=[.025,.05],default=.05)
    p.add_argument('--audit',default='697f')
    p.add_argument('--parent',default='691b:3')
    p.add_argument('--source',type=Path,default=Path('experiments/s554b.json'))
    p.add_argument('--scenes',nargs='+',default=['flat','0','4','8'])
    p.add_argument('--workers',type=int,default=5);p.add_argument('--ticks',type=int,default=349)
    p.add_argument('--gens',type=int,default=27);p.add_argument('--seed',type=int,default=6997712)
    p.add_argument('--dims',type=int,default=21)
    p.add_argument('--penalty',type=float,default=1.)
    p.add_argument('--prior',type=float,default=.169)
    p.add_argument('--radius',type=float,default=.091)
    p.add_argument('--burn',type=int,default=118)
    p.add_argument('--cut',type=int,default=155)
    p.add_argument('--reuse',action='store_true')
    main(p.parse_args())
