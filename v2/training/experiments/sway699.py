"""Reduce forward sway on a steady sidestep with 5-second motor limits.

Optimize entry from calibrated nominal and original SDK state packets.

Both 2.5 and 5 cm/s operate on their own physical demand and start
histories. One bank is generated for each speed and combined separately.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time,copy
import numpy as np,torch
from . import lateral411 as lat
from .learn499 import good,root,sha,KEYS,save
from .entry639 import profile,losses as small
from .kick627 import losses as regular
from .fine638 import starting,propose
from .seed640 import Restart,link,read,graph,P

from .seed640 import sdk

def init(net,cmd,n,base,burn):
    global origin,frames,target,begin,initial
    link.initialize(net,{})
    frames=n;target=cmd;origin={};begin=burn;initial=base

def advance(key):
    # The phase gate is zero for all of these samples in every proposal.
    # Cache the solver, delayed motor packet and previous policy action.
    if key=='flat':
        opening,_=lat.context('flat')
        opening.obs[0,7]=target
        sim=opening.batch([0],1)
        h=np.empty((frames,28),'f')
        feed={'obs':sim.obs,'par':initial[None]}
        for j in range(frames):
            h[j]=sim.step(link.engine.run(None,feed)[0])[0,:28]
            if j+1==begin:
                saved=copy.copy(opening)
                saved.starts=[copy.copy(sim.ds[0])];saved.obs=sim.obs.copy()
        return saved,h
    actor=Restart(int(key))
    h=actor.run(initial,frames,target)
    prev=None
    original_tick=sdk.tick
    def record(*args,**kw):
        nonlocal prev
        out=original_tick(*args,**kw)
        prev=out.copy()
        return out
    try:
        sdk.tick=record
        actor.run(initial,begin,target)
    finally:sdk.tick=original_tick
    @link.bridge
    def capture(sensor,action):
        actor.last=np.ctypeslib.as_array(sensor,shape=(57,))[41:].copy()
        np.ctypeslib.as_array(action,shape=(16,))[:]=actor.last
        return 0
    sdk.lib.offline_actor630(capture)
    try:sdk.tick(actor.handle,sdk.publish(actor.state,np.zeros(3,'f')),True,actor.state.time)
    finally:sdk.lib.offline_actor630(None)
    actor.initial=(copy.copy(actor.state),prev,*actor.initial[2:])
    return actor,h

def replay(job):
    i,key,values=job
    fresh=key not in origin
    if fresh:origin[key]=advance(key)
    captured,ref=origin[key];h=ref.copy()
    if key=='flat':
        sim=captured.batch([0],1)
        feed={'obs':sim.obs,'par':values[None]}
        for j in range(begin,frames):
            h[j]=sim.step(link.engine.run(None,feed)[0])[0,:28]
    else:
        h[begin:]=captured.run(values,frames-begin,target)
    if i==0 or np.array_equal(values,initial):
        np.testing.assert_array_equal(h,ref,err_msg='lost restart '+key)
    return i,key,h

def weights(a):
    # Sagittal correction and optional readjustment of the normal cycle.
    p={}
    axes=dict(shift=.0047,lead=.0033,hand=.0032,cross=.0038,
              stance=.0037,carry=.0032,rock=.008,spring=.009)
    from s10.control import FINISH_KNOTS
    if a.mode!='flex':
        del axes['rock'],axes['spring']
    if a.mode=='narrow':
        del axes['lead'],axes['hand']
    for axis,value in axes.items():
        for k in range(FINISH_KNOTS):
            p[f'forestep_{axis}_{k:02d}']=value
    if a.mode in ('flex','close'):
        for axis,value in dict(slide=.00221,spin=.00114,roll=.00116,diagonal=.001,
                               wide=.00144,front=.00093,heave=.00123).items():
            for k in range(FINISH_KNOTS):
                p[f'stride_{axis}_{k:02d}']=value
    return p

def fourier_basis(a,quant):
    from s10.control import FINISH_KNOTS
    n=FINISH_KNOTS
    axes=list(dict.fromkeys(k.split('_')[1] for k in quant))
    if len(quant)!=len(axes)*n:raise ValueError('periodic controls only')
    ph=np.arange(n)*2.*np.pi/n
    allm=[];prior=[]
    for j,axis in enumerate(axes):
        swing=axis in ('shift','lead','hand','cross','stance','carry','rock','spring')
        for f in range(n//2+1):
            for b in range(1 if f in (0,n//2)else 2):
                v=np.zeros(len(quant))
                v[j*n:(j+1)*n]=(np.sin(ph*f) if b else np.cos(ph*f))
                allm.append(v)
                scale=dict(shift=1.93,lead=1.41,hand=1.36,cross=1.41,stance=1.24,
                    carry=1.1,rock=.58,spring=.51,slide=3.65,spin=1.24,roll=1.16,
                    diagonal=1.18,wide=1.15,front=1.,heave=.89)[axis]
                q=(3.5 if f==1 else 1.63 if f in (2,3,5) else .72)if swing else (2.74 if f in (2,4,6) else .92)
                prior.append(scale*(.15 if f==0 else q)*min(1.,6./(f+.13)))
    return np.stack(allm),np.array(prior)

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
    for load in ((1.,1.14,.62,.42),(1.,.19,.3,.15),(1.,2.38,.94,.84)):
        H,g,h=[sum(w*v[j] for w,v in zip(load,raw))for j in range(3)]
        for ridge,damp,cap,rate in ((.060,.71,1.59,1.),(.021,.22,2.53,.91),(.008,.054,2.86,.66),(.006,.007,1.33,.48)):
            delta=np.linalg.solve(H+np.diag(ridge*den+damp*h),-g-.23*ridge*prior)
            shift=delta@basis
            choices.append(shift*min(rate,cap/(abs(shift).max()+1.e-9)))
    return np.stack(choices)

def reference(a):
    def average(q,n):
        x=np.r_[np.zeros_like(q[:1]),np.cumsum(q,axis=0)]
        return np.sqrt((x[n:]-x[:-n])/n)
    ref={}
    for s in a.scenes:
        if s=='flat':continue
        speed='dds' if a.command==.025 else 'physical'
        f=P/'stage302/extended'/('s392a-60-'+s)/(speed+'_y-official.npz')
        with np.load(f,allow_pickle=False)as z:
            square=(z['torque'][:a.ticks].astype('d')**2).mean(1)
        ref[s]=average(square,250)
    return ref

def losses(history,cut,focus,focus_penalty,ref,target):
    """Penalize cyclic fore-aft travel and sudden lateral speed changes."""
    h=history[cut:].astype(float)
    x,y,w=[h[:,:,i]for i in range(3)]
    theta=history[:,:,2].astype(float).cumsum(0)*.02
    delta_x=.02*np.cumsum(history[:,:,0]*np.cos(theta-.01*history[:,:,2])-
          history[:,:,1]*np.sin(theta-.01*history[:,:,2]),axis=0)
    a=theta[cut:]
    q=delta_x[cut:]
    wx,wy=h[:,:,6],h[:,:,7]
    gy=np.hypot(wx,wy)
    dv=h[:,:,9]
    torque=np.sqrt(h[:,:,12:28].mean(0))
    c=1./np.sqrt(len(y))
    def rise(t):return good(t-t[0])
    def top(t):return abs(t).max(0)
    def roll(b,n):
        z=np.concatenate([np.zeros_like(b[:1]),b.cumsum(0)],0)
        return (z[n:]-z[:-n])/n
    def harmonic(v):
        phase=np.arange(len(v),dtype=float)*(.02*2.*np.pi*focus)
        g=phase[None,:]*np.arange(1,9)[:,None]
        pair=np.vstack([np.sin(g),np.cos(g)])
        return pair@(v-v.mean(0))*(2./len(v))
    y0=y-target
    vx=x-x.mean(0)
    yy=roll(y,10)
    slope=np.diff(y,axis=0)
    sd=y.std(0)
    low=y.min(0);peak=y.max(0);weak=yy.min(0)
    r=torque-torque[0];heat=good(r)
    hscale=np.array([.045,.056,.067,.008]*4)
    hscale[7]=.00084;hscale[5]=.009;hscale[6]=.017
    small=target<.03
    floor=.006 if small else .026
    limit=.046 if small else .074
    # Swing envelope excludes the initial push. Measure instantaneous
    # minima over the interval that can be modified by the periodic drive.
    trans=np.vstack((harmonic(y)/.00121,c*y0/.00139,c*(yy-target)/.00148,
        c*good(floor-y)/.00058,c*good(y-limit)/.00061,
        c*slope/.00261,c*good(floor+.007-yy)/.00104,
        good(.002-y)/.00065,(y.mean(0)-target)/.00072))
    heading=np.vstack((c*w/.017,c*a/.0053,c*q/.0037,c*x/.00117,
        harmonic(vx)/.00082,c*np.diff(x,axis=0)/.00144,c*roll(x,7)/.00183,
        c*good(abs(a)-.008)/.0023,rise(top(theta))/.00156,
        rise(top(delta_x))/.00154,c*good(abs(q)-.007)/.0037))
    motion=np.vstack((c*gy/.018,c*dv/.034,harmonic(wx)/.011,harmonic(wy)/.012,
        c*np.diff(w,axis=0)/.039,rise(root(gy))/.0025,rise(root(dv))/.0022,
        c*good(gy-.12)/.015,c*good(dv-.155)/.031))
    force=np.vstack((heat.T/hscale[:,None],r[:,7]/.0021,r[:,6]/.034,
                    r[:,5]/.025,c*good(h[:,:,10]-7.5)/2.6))
    exposure=np.zeros_like(heat)
    if ref is not None:
        win=np.sqrt(roll(history[:,:,12:28].astype(float),250))
        thermal_diff=win-ref[:,None,:]
        upper=thermal_diff.max(0)
        slack=np.zeros(16)
        if not small:slack[5:8]=[.0001,.0015,-.00381]
        exposure=good(upper+slack)
        exposure[:,7]+=good(thermal_diff[87:,:,7].max(0)+.00021)
        hold=good(thermal_diff[87:,:,6]+.0017).mean(0)
        force=np.vstack((force,exposure.T/np.array([.035,.029,.026,.004,.024,.0024,.0025,.00058,
                             .039,.042,.049,.011,.038,.051,.043,.012])[:,None],hold/.0021))
    else:
        hold=np.zeros(len(sd));upper=r
    slip=root(x)*128011+root(roll(x,7))*42676+root(np.diff(x,axis=0))*44591
    slip+=top(x)*14602+root(w)*10381+rise(root(w))*26854
    slip+=root(a)*5854+root(q)*10133
    speed=sd*112516+root(slope)*31517+root(yy-target)*45103
    speed+=good(floor-low)*15514+good(peak-limit)*16471+abs(y.mean(0)-target)*43819
    speed+=good(.0021-low)*133927+good(.003-history[123:,:,1].min(0))*159213
    risk=rise(root(gy))*36357+rise(root(dv))*44156+root(gy)*6824+root(dv)*9752
    risk+=rise(top(theta))*31568+rise(top(delta_x))*28367+top(a)*8171+top(q)*9903
    thermal=(heat/hscale).sum(1)*18+heat[:,7]*57411+heat[:,5]*2819+heat[:,6]*2041
    violation=good(root(dv)-root(dv)[0]-.0017)*131748+good(root(gy)-root(gy)[0]-.0016)*97455
    violation+=good(top(theta)-top(theta)[0]-.0028)*42333+good(top(delta_x)-top(delta_x)[0]-.0018)*51811
    violation+=good(sd-sd[0]-.00027)*307514+good(abs(y.mean(0)-target)-.00078)*171355
    violation+=exposure[:,5]*19017+exposure[:,6]*31334+exposure[:,7]*175412+hold*21697
    score=speed+slip*focus_penalty+.33*thermal+risk+violation
    report=np.stack((top(theta),peak,root(slope),top(delta_x),root(w),low,
           y.mean(0),sd,weak,root(gy),root(dv),upper[:,5],upper[:,6],upper[:,7],
           root(y0),root(x),history[123:,:,1].min(0),sd),1)
    return [trans*1.27,heading*1.29*focus_penalty,motion,force],score,report

def engine_for(a):
    if a.native=='ort':return graph()
    where=P/'stage697'
    src=where/a.native
    v=read(src/(a.verified+'.json'))
    assert v['source']==sha(where/'dev.onnx')and v['runner']==sha(Path('build/native613.so'))
    assert v['compiled']==sha(src/'model.so')and v['inputs']==sha(src/'spec.json')
    assert sum(t[2]for t in v['tests']if t[0].endswith(':'+str(a.command)) or ':' not in t[0])>=9000
    p=read(P/'stage640'/(a.audit+'.json'))
    assert p['native']==a.native and p['sdk']==sha(link.RUNNER)
    assert p['bridge']==sha(Path(link.__file__))
    assert sum(q['steps']for q in p['tests'])>=5400
    return src

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage699')/a.name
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
    moves=np.zeros((15,len(table)))
    moves[:]=rng.standard_normal(moves.shape)*.0065
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(net,a.command,a.ticks,base,a.burn))as jobs:
        for g in range(a.gens):
            amp=a.radius*(1.-.64*g/a.gens)*[.81,1.17,.42,.29,.63][g%5]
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
            if g%3==2:level=np.roll(level,4)*1.38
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
