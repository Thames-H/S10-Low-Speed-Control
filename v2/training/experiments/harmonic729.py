"""Estimate and cancel repeatable x, y and yaw motion during a sidestep.

Use phase harmonics with the measured stride frequency. Identify a local
response by exciting each control in both directions. Solve several small
regularized systems, run each proposed update through the original physics
and SDK feedback, and retain only a tested score. Do not use simulator
velocity or timing as a policy input.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time
import numpy as np,torch
from .learn499 import good,root,sha,KEYS,save
from .fine638 import starting
from .sway699 import init,replay,engine_for,reference

def harmonics(a):
    # Axis sizes correspond to the native position/angle channels.
    q={
        'stride_slide':(.00361,[2,4,6,8,1,3,5]),
        'stride_spin':(.00227,[1,3,5,7,2,4]),
        'stride_roll':(.00262,[2,4,6,1,3,5]),
        'stride_diagonal':(.00231,[1,3,5,7,2,4]),
        'stride_wide':(.00263,[1,3,5,2,4,6]),
        'stride_front':(.00208,[1,3,5,2,4,6]),
        'stride_heave':(.00184,[1,3,5,2,4,6]),
        'forestep_shift':(.00461,[1,3,5,7,2,4]),
        'forestep_hand':(.00425,[1,3,5,7,2,4]),
        'forestep_lead':(.00393,[1,3,5,2,4]),
        'forestep_cross':(.00407,[1,3,5,2,4]),
        'forestep_stance':(.00439,[1,3,5,2,4]),
        'forestep_carry':(.00378,[1,3,5,2,4])}
    if a.mode=='motion':
        q={k:v for k,v in q.items() if k in ['stride_slide','stride_spin','stride_roll',
             'forestep_shift','forestep_hand','forestep_lead','forestep_cross']}
    n=20
    ph=np.arange(n)*2.*np.pi/n
    table={};basis=[];priority=[]
    for i,(k,(gain,parts))in enumerate(q.items()):
        for j in range(n):table[f'{k}_{j:02d}']=gain
        for j,f in enumerate(parts):
            for fcn in (np.cos,np.sin):
                u=np.zeros(len(q)*n)
                u[i*n:(i+1)*n]=fcn(f*ph)
                basis.append(u)
                p=2.1 if j<3 else .67
                if k=='stride_slide':p*=3.41 if f%2==0 else .84
                if k=='stride_spin':p*=2.21 if f%2==1 else .9
                if k in ('forestep_shift','forestep_hand'):p*=2.56
                priority.append(p)
    return table,np.stack(basis),np.array(priority)

def project(history,cut,focus,weight,ref,target):
    data=history.astype('d')
    count=round(4.*50./focus)
    if cut+count>len(data):raise ValueError('need four steady cycles')
    h=data[-count:]
    x,y,w=h[:,:,0],h[:,:,1],h[:,:,2]
    wx,wy=h[:,:,6],h[:,:,7]
    dv=h[:,:,9]
    theta=.02*data[:,:,2].cumsum(0)
    mid=theta-.01*data[:,:,2]
    along=data[:,:,0]*np.cos(mid)-data[:,:,1]*np.sin(mid)
    xproj=.02*along.cumsum(0)
    t=np.arange(count)*(.02*2.*np.pi*focus)
    phase=np.arange(1,10)[:,None]*t[None,:]
    design=np.concatenate((np.sin(phase),np.cos(phase),np.ones((1,count))),axis=0)
    P=np.linalg.pinv(design.T)[:-1]
    def wave(v,prior):
        return (P@v)*np.tile(prior,2)[:,None]
    def top(z):return abs(z).max(0)
    def worse(z):return good(z-z[0])
    def roll(z,n):
        c=np.concatenate([np.zeros_like(z[:1]),z.cumsum(0)])
        return (c[n:]-c[:-n])/n
    c=1./np.sqrt(count)
    short=roll(y,10)
    var=y.std(0)
    speed=y.mean(0)
    step=round(2.*50./focus)
    onset=data[cut:,:,1]
    curve=np.diff(y,axis=0)
    rate=np.diff(w,axis=0)
    gy=np.hypot(wx,wy)
    small=target<.03
    lower=.005 if small else .027
    upper=.045 if small else .072
    hh=h[:,:,12:28]
    load=np.sqrt(hh.mean(0))
    change=load-load[0]
    avg=np.sqrt(hh.mean((0,2)))
    trans=np.vstack((wave(y,[.71,1.66,.99,1.63,1.,1.49,.91,1.28,.76])/.0017,
                   c*(y-target)/.0016,c*curve/.003,c*good(lower-y)/.00103,
                   c*good(y-upper)/.00112,c*(short-target)/.00172,
                   (speed-target)/.00084,good(.002-onset)/.0013))
    heading=np.vstack((wave(x,[1.78,.96,1.28,.97,1.11,.92,1.,.76,.72])/.00169,
                   wave(w,[1.05,.88,1.17,.73,1.73,.7,1.,.73,.72])/.0061,
                   c*rate/.024,c*x/.0021,c*np.diff(x,axis=0)/.00193,
                   c*theta[-count:]/.0041,c*xproj[-count:]/.0049,
                   x.mean(0)/.00083,along[-count:].mean(0)/.00052,w.mean(0)/.00155,
                   c*roll(along[-count:],step)/.0013,
                   worse(top(theta))/.00185,worse(top(xproj))/.00107))
    posture=np.vstack((c*gy/.018,c*dv/.037,worse(root(gy))/.0019,worse(root(dv))/.0026,
              c*np.diff(wx,axis=0)/.018,c*np.diff(wy,axis=0)/.018,
              c*good(gy-.143)/.019,c*good(dv-.16)/.032))
    heat=np.vstack((good(change).T/np.array([.033,.043,.053,.0047]*4)[:,None],
           worse(avg)/.007,change[:,5]/.023,change[:,6]/.028,change[:,7]/.002))
    margin=change
    thermal=worse(avg)*19873+(avg-avg[0])*3481
    if ref is not None:
        win=np.sqrt(roll(data[:,:,12:28],250))
        margin=(win-ref[:,None,:]).max(0)
        tolerance=np.zeros(16)
        if not small:tolerance[7]=.00352
        exceed=good(margin-tolerance)
        heat=np.vstack((heat,exceed.T/np.array([.042,.04,.04,.004,.037,.0034,.0036,.00049,
                                     .042,.045,.061,.009,.042,.043,.062,.009])[:,None]))
        thermal+=(exceed[:,5]+exceed[:,6])*31841+exceed[:,7]*199611
    flow=var*175719+root(curve)*36335+root(short-target)*84821+abs(speed-target)*84418
    flow+=good(lower-onset.min(0))*14496+good(onset.max(0)-upper)*17781
    flow+=good(.00177-data[120:,:,1].min(0))*284411+good(.00339-onset.min(0))*127402
    flow+=good(abs(speed-target)-.00081)*214771
    align=root(x)*153684+root(w)*32156+root(rate)*15111+root(np.diff(x,axis=0))*35641
    align+=top(theta)*11639+top(xproj)*20734+abs(w.mean(0))*19370
    align+=abs(along[-count:].mean(0))*120134+abs(x.mean(0))*73317
    align+=good(top(xproj)-.008)*61017+good(top(theta)-.015)*55818
    gait=root(gy)*11596+root(dv)*14837+worse(root(gy))*64715+worse(root(dv))*68234
    gait+=good(root(gy)-root(gy)[0]-.0018)*118635+good(root(dv)-root(dv)[0]-.0018)*173497
    gait+=worse(var)*173329+good(root(w)-root(w)[0]-.0016)*44957
    score=flow+weight*align+gait+thermal
    report=np.stack((top(theta),y.max(0),root(curve),top(xproj),root(w),onset.min(0),speed,var,
        short.min(0),root(gy),root(dv),margin[:,5],margin[:,6],margin[:,7],avg,root(x),
        data[120:,:,1].min(0),var),1)
    return [trans,heading*weight,posture,heat],score,report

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
    for load in ((1.,.91,.78,.55),(1.,.28,.51,.29),(1.,1.76,.94,1.26)):
        H,g,h=[sum(w*v[j] for w,v in zip(load,raw))for j in range(3)]
        for ridge,damp,cap,rate in ((.046,.26,1.39,1.),(.014,.066,2.4,.91),(.002,.007,2.6,.71),(.00037,.0006,1.41,.48)):
            delta=np.linalg.solve(H+np.diag(ridge*den+damp*h),-g-.23*ridge*prior)
            shift=delta@basis
            choices.append(shift*min(rate,cap/(abs(shift).max()+1.e-9)))
    return np.stack(choices)

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage729')/a.name
    dest.mkdir(exist_ok=False,parents=True)
    pool,base=starting(a)
    ref=reference(a)
    if not a.reuse:raise ValueError('use a calibrated starting point')
    parent=base.copy()
    table,basis,weight=harmonics(a);indices=np.array([KEYS.index(k)for k in table])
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

    velocity=np.zeros(len(table))
    moves=np.zeros((15,len(table)))
    moves[:]=rng.standard_normal(moves.shape)*.0065
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(net,a.command,a.ticks,base,a.burn))as jobs:
        for g in range(a.gens):
            amp=a.radius*(1.-.64*g/a.gens)*[.72,1.27,.35,.18,.43,.64,.098][g%7]
            subset=rng.choice(len(basis),d,replace=False,p=weight/weight.sum())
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
                r,c,m=project(stats[key],a.cut,a.focus,a.penalty,ref.get(key),a.command)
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
            if g%5==1:level*=.34
            if g%7==0:level*=.156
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
    p.add_argument('--mode',default='all',choices=['all','motion'])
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
