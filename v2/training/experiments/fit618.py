"""Directly fit the velocity ripple and roll on moving continuations.

Each scenario starts with full action history, delay state, capsule or
cylindrical contacts, and the prescribed load. Evaluate both signs of
a selected set of Fourier coefficients in independent one-row simulations.
Fit coupled damped corrections, then accept them using the measured
time series. Full cold-start trials and the official deployment graph
are deliberately separate.
"""
import argparse,copy,time
from pathlib import Path
import numpy as np,torch,multiprocessing as mp
from . import lateral411 as lat,reshape463 as scenarios,learn496 as spectral
from .learn499 import KEYS,save,sha,Pool,good,root
from .learn536 import suggest
from .wheel419 import monitor
from .search616 import session,graph,C,read
from .cycle593 import warm

def boot(net,start):
    global actor,worlds
    torch.set_num_threads(1)
    actor=session(net);worlds=start

def trial(row):
    idx,key,par=row
    init,noise,_=worlds[key]
    n=len(noise);sim=init.batch([0],1)
    sensors=monitor(sim,n)
    allrows=np.empty((n,64),'f')
    p=par[None]
    for i in range(n):
        actions=actor.run(None,{'obs':sim.obs+noise[i:i+1],'par':p})[0]
        allrows[i,:48]=sim.step(actions)[0]
    del sim.step
    allrows[:,48:]=sensors[:,0,:]
    if allrows[:,46].any() or not np.isfinite(allrows).all():raise ValueError('simulation fault')
    return key,idx,allrows

def objective(h,start,a):
    z=h[start:].astype('d')
    x,y,w=[z[:,:,j]for j in range(3)]
    wx=z[:,:,6];wy=z[:,:,7]
    gyro=np.hypot(wx,wy)
    def norm(q):return root(q)
    def rr(q):return q.max(0)-q.min(0)
    def top(q):return abs(q).max(0)
    def hi(q):return good(q-q[0])
    def lo(q):return good(q[0]-q)
    def absfreq(q):return spectral.amplitudes(q)
    def vec(q):return q.reshape(-1,q.shape[1])
    def avg(q):return q.mean(0)
    def meanwin(q,k):
        u=np.concatenate((np.zeros_like(q[:1]),q.cumsum(0)),0)
        return (u[k:]-u[:-k])/k
    steps=len(z);r=steps**-.5
    theta=w.cumsum(0)*.02
    forward=x-y*(theta-.01*w)
    pos=forward.cumsum(0)*.02
    vy=y-.05
    fx=absfreq(x);fy=absfreq(vy);fw=absfreq(w)
    fwx=absfreq(wx);fwy=absfreq(wy)
    load=np.sqrt(z[:,:,12:28].mean(0))
    creep=abs(avg(vy)-avg(vy)[0])
    delta=np.diff(y,axis=0)
    smooth=meanwin(y,6)
    drift=top(pos)
    turn=top(theta)
    dv=z[:,:,9]
    change=np.diff(dv,axis=0)
    height=z[:,:,48:52]*1000.
    normal=z[:,:,52:56];slip=z[:,:,56:60]
    clearance=np.quantile(height,.95,axis=0)
    low=clearance.min(1)
    peak=normal.max((0,2))
    slide=slip.sum((0,2))*1000./normal.sum((0,2)).clip(min=.1)
    ratio=(normal>5.).mean(0)
    left=good(clearance[0]-.071-clearance)
    total=normal.sum(2)
    pressure=total.std(0)
    # The second, fourth and sixth harmonics dominate lateral speed.
    tilt=np.hypot(norm(wx),norm(wy))
    basew=np.array([.6,1.08,.76,1.02,.81,1.14,.81,1.03]*2)[:,None]
    travel=np.vstack((basew*fy/.00124,r*vy/.00187,r*delta/.00353,
          (avg(vy)-avg(vy)[0])/.00068,r*(smooth-.05)/.0016,
          r*good(.031-y)/.00089,r*good(y-.073)/.0011,r*np.diff(delta,axis=0)/.0062,
          good(.024-y.min(0))/.0026,good(y.max(0)-.079)/.0039))
    turnloss=np.vstack((fw/.012,fx/.0043,r*w/.013,r*x/.0062,r*theta/.0039,
          r*pos/.0027,hi(drift)/.00147,hi(turn)/.0031,hi(norm(w))/.0026))
    posture=np.vstack((fwx/.0092,fwy/.0082,r*wx/.017,r*wy/.016,
          r*np.diff(wx,axis=0)/.033,r*np.diff(wy,axis=0)/.032,
          r*dv/.044,r*change/.066,hi(norm(dv))/.00094,
          r*(total-avg(total))/9.,hi(pressure)/1.18,hi(peak)/8.6,hi(slide)/.71,
          good(1.92-clearance).T/.062,left.T/.082,(ratio-ratio[0]).T/.041))
    temp=np.vstack((load[:,7]/.0072,hi(load[:,7])/.00062,hi(load[:,5])/.0079,
          hi(load[:,6])/.0069,hi(load[:,4])/.021,good(load-load[0]).T/.017,
          np.sqrt((load**2).mean(1))/.067))
    # Re-rank coupled proposals by actual tracking, not the linearized loss.
    continuity=y.std(0)*32882+norm(smooth-.05)*15982+norm(delta)*9911
    continuity+=good(.023-y.min(0))*12404+good(y.max(0)-.078)*5099
    balance=tilt*11263+norm(dv)*10422+norm(change)*3164+pressure*3.52+slide*3.13
    heading=norm(w)*4123+norm(x)*3587+turn*1657+drift*1740
    safety=good(1.89-low)*843+lo(low)*116+left.max(1)*251+hi(slide)*10.5
    safety+=hi(peak)*.97+hi(pressure)*9.1+good(hi(load[:,7])-.00025)*62019
    safety+=good(hi(load[:,6])-.006)*4018+good(hi(load[:,5])-.004)*3002
    safety+=hi(load).sum(1)*212+good(hi(norm(w))-.0009)*9876
    safety+=good(hi(tilt)-.00044)*19226+good(hi(norm(dv))-.00038)*20645
    safety+=good(creep-.00063)*79164+hi(drift)*4815
    if a.mode=='quiet':wt=[.86,1.,1.83,1.45]
    elif a.mode=='travel':wt=[1.68,.95,.93,1.15]
    else:wt=[1.32,1.,1.23,1.38]
    quality=continuity*wt[0]+heading*wt[1]+balance*wt[2]+safety*wt[3]
    stats=np.stack([y.std(0),norm(smooth-.05),norm(delta),avg(y),y.min(0),y.max(0),
        tilt,norm(dv),norm(w),norm(x),turn,drift,low,slide,pressure,peak,
        load[:,5],load[:,6],load[:,7],np.hypot(fy[1],fy[9])],axis=1)
    return [z*w for z,w in zip((travel,turnloss,posture,temp),wt)],quality,stats

def frequencies(a):
    a.kind='all';a.modes=6
    bank=spectral.profile(a)
    even=[2,4,6];odd=[1,3,5]
    mode=dict(together=even,twist=odd,wide=odd,height=even,tilt=even,fold=odd,
          slide=even,turn=odd,diagonal=odd,heave=even,roll=even,split=odd,spread=odd,
          reach=even,center=even,pitch=odd)
    if a.all:
        table=dict(bank)
    else:
        table={k:v for k,v in bank.items()if int(k[-1])in mode[k.split('_')[1]]}
    for k,sc,modes in [('roll_speed',.0104,[1,2,3]),('steer',.0164,[1,2,3]),
                ('knee_diag',.00064,[1,3]),('knee_pitch',.0005,[1,3]),('sway',.00087,[2]),
                ('balance',.00068,[1,2]),('knee_roll',.00056,[2,3])]:
        for j in modes:
            for z in 'cs':table[f'{k}_{z}{j}']=sc
    table.update(clear_time_fl=.0027,clear_time_fr=.0026,clear_time_hr=.0022,clear_time_hl=.0023,
          clear_fl=.00029,clear_fr=.0003,clear_hl=.00025,clear_hr=.00025,
          clear_span=.017,clear_press=.00018,clear_roll=.00042,clear_transfer=.00041,
          guide_threshold=.36,guide_cap=.00043,guide_unload=.014,front_roll_d=.025)
    return table

def solve(a):
    torch.set_num_threads(1);tic=time.monotonic()
    lat.context=scenarios.world
    out=Path('experiments/stage618')/a.name
    out.mkdir(parents=True,exist_ok=False)
    seed=np.random.default_rng(a.seed)
    pool=Pool(a.source);base=pool.base.copy();parent=base.copy()
    spectral.frequency=float(base[KEYS.index('freq')])
    table=frequencies(a)
    idx=np.array([KEYS.index(k)for k in table])
    limits=np.array(list(table.values()))
    d=a.dims;first=d*2+2;extra=22;size=first+extra
    weights=np.array([1.8 if k.startswith(('path_slide','cadence_together','cadence_twist','path_turn'))else
          1.36 if k.startswith(('path_','cadence_')) else 1.12 if k.startswith('clear_') else .82 for k in table])
    reg=np.array([.74+.029*int(k[-1])**2 if k[-1].isdigit()else 1.29 for k in table])
    penalty=reg*reg
    model=graph() if a.native=='ort'else C/a.native
    if a.native!='ort':
        verified=read(model/(a.verified+'.json'))
        assert verified['compiled']==sha(model/'model.so')and verified['runner']==sha(Path('build/native613.so'))
        assert verified['inputs']==sha(model/'spec.json')and sum(t[2] for t in verified['tests'])>=9000
    spec=dict(source=str(a.source),sha=sha(a.source),policy=str(a.policy),policy_sha=sha(a.policy),
          mode=a.mode,dims=d,table=table,groups=a.groups,ticks=a.ticks,burn=a.burn,seed=a.seed,
          radius=a.radius,gens=a.gens,native=a.native,verified=a.verified,
          controller=sha(Path('s10/control.py')),script=sha(Path(__file__)))
    save(out/'plan.json',spec)
    stock=lat.b.policy_session(a.policy)
    fast=session(model)
    class Check:
        def run(self,unused,feed):
            y=stock.run(None,feed)[0]
            est=fast.run(None,dict(par=base[None],**feed))[0]
            np.testing.assert_array_equal(est,y)
            return [est]
    worlds={}
    for combo in a.groups:
        for key in combo.split(','):
            if key not in worlds:
                label,k=key.split('@');off=int(k)
                worlds[key]=warm(lat.load_world(label,off+a.ticks),Check(),off)
    print(a.name,'checked',list(worlds),len(table),round(time.monotonic()-tic,2),flush=True)
    moves=seed.normal(size=(extra,len(idx)))*.003
    speed=np.zeros_like(moves[0])
    weight_history=weights.copy()
    with mp.get_context('fork').Pool(a.workers,initializer=boot,initargs=(model,worlds))as jobs:
        for g in range(a.gens):
            labels=a.groups[(g//a.repeat)%len(a.groups)].split(',')
            subset=seed.choice(len(idx),d,replace=False,p=weight_history/weight_history.sum())
            amp=a.radius*(1.-.71*g/a.gens)*[1.,.68,.34,1.42,.49,.23,.63][g%7]
            rows=np.repeat(parent[None],size,axis=0);rows[0]=base
            perturb=np.zeros((size,len(idx)))
            perturb[2:2+d,subset]=np.eye(d)*amp
            perturb[2+d:first]=-perturb[2:2+d]
            perturb[first:]=moves
            rows[2:,idx]=np.clip(parent[idx].astype('d')+perturb[2:]*limits,pool.lo[idx],pool.hi[idx])
            h={label:np.empty((a.ticks,size,64),'f')for label in labels}
            tasks=[(j,label,p)for j,p in enumerate(rows)for label in labels]
            for label,j,measure in jobs.imap_unordered(trial,tasks):h[label][:,j]=measure
            b=[];summaries=[];scores=[]
            for name in labels:
                parts,cost,summary=objective(h[name],a.burn,a)
                b.append(parts);summaries.append(summary);scores.append(cost-cost[0])
            value=np.stack(summaries);val=np.stack(scores)
            regterm=(((rows[:,idx]-base[idx])/limits)**2*penalty).sum(1)
            cost=val.mean(0)+.39*val.max(0)+.14*val[0]+regterm*7.9
            if not np.isfinite(cost).all():raise ValueError('invalid cost')
            j=int(np.argmin(cost))
            # A small range of damping terms guards against changed contact times.
            space=[np.vstack(m)/np.sqrt(len(m))for m in zip(*b)]
            delta=(parent[idx]-base[idx])/limits
            steps=suggest(space,amp,d,delta[subset],penalty[subset],np.zeros(d))
            # Track columns with repeated improvements without dropping the others.
            gains=cost[1]-np.minimum(cost[2:2+d],cost[2+d:first])
            weight_history[subset]=.78*weight_history[subset]+.22*weights[subset]*(1.+np.clip(gains/14.,-.48,2.7))
            shift=(rows[j,idx]-parent[idx])/limits
            keep=seed.choice(len(steps),extra-5,replace=False)
            levels=np.array([.28,.54,.83,.24,.78,.37,.41,.54,.68,.86,.25,.19,.92,.54,.45,.18,.77])
            moves.fill(0.)
            moves[:len(keep),subset]=steps[keep]*levels[:,None]
            moves[:len(keep)]-=shift
            speed=.42*speed+.73*shift
            top=2+np.argsort(cost[2:first])[:5]
            moves[-5]=.65*shift if j!=1 else perturb[top[0]]*.41
            moves[-4]=-.47*shift if j!=1 else perturb[top[1]]*.39
            moves[-3]=speed
            moves[-2]=.57*perturb[top[:3]].sum(0)-shift
            moves[-1]=.34*perturb[top].sum(0)-shift
            parent=rows[j].copy()
            for k in dict.fromkeys([*np.argsort(cost)[:4],np.argmin(cost+value[:,:,0].mean(0)*27603),
                    np.argmin(cost+value[:,:,6].mean(0)*12209)]):
                pool.add(rows[k],round=g,row=int(k))
            np.savez_compressed(out/f'round-{g:03d}.npz',cost=cost,domains=val,metrics=value,
                    values=rows[:,idx],best=j,subset=subset)
            means=value[:,j].mean(0)
            print(g,j,round(cost[j],2),labels,'ripple gyro dv yaw-rate clearance',
                  means[[0,6,7,8,12]].round(5).tolist(),'vel',round(means[3],5),'sec',
                  round(time.monotonic()-tic,2),flush=True)
    pool.store(out.parent/(a.name+'.json'),plan=spec)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--source',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--native',default='ort');p.add_argument('--verified')
    p.add_argument('--groups',nargs='+',default=['flat@308,seat0@295','flat@308,seat8@322','flat@281,seat4@299'])
    p.add_argument('--mode',choices=['travel','quiet','balance'],default='balance')
    p.add_argument('--seed',type=int,default=133067)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--dims',type=int,default=26)
    p.add_argument('--gens',type=int,default=60);p.add_argument('--ticks',type=int,default=165)
    p.add_argument('--burn',type=int,default=48);p.add_argument('--radius',type=float,default=.106)
    p.add_argument('--repeat',type=int,default=4);p.add_argument('--all',action='store_true')
    args=p.parse_args()
    if args.ticks-args.burn<100 or args.burn<25:raise ValueError('insufficient period')
    solve(args)
