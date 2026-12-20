"""Smooth repeated lateral speed variations at twice the measured gait rate.

Minimize paired residuals of the SDK body velocity over complete stance
cycles. Joint-load, pose and startup guards use the same physical histories.
All episodes are in the fixed development set. The controller has no input
that identifies a simulator, seed or an individual trajectory.
"""
import argparse,time,json,multiprocessing as mp
from pathlib import Path
import numpy as np
from . import rollD35 as rig
from .fitD36 import evaluate,batch
from .rollD35 import read,P,digest,save,KEYS,CONFIG
from .sensitiveD81 import signals as base_signals,metrics as base_metrics

def geometry():
    d={}
    for field,step in dict(together=.00034,twist=.00026,wide=.00028,fold=.00056,tilt=.00046,height=.00043).items():
        for j in [1,2,3,4]:
            for k in 'cs':d[f'cadence_{field}_{k}{j}']=step
    ix=np.array([KEYS.index(k)for k in d])
    return list(d),ix,np.array(list(d.values())),np.array([CONFIG[k][:2]for k in d]).T

def signals(h,freq):
    z=base_signals(h)
    tail=slice(min(100,h.shape[2]//3),None)
    n=h[:,:,tail].shape[2]
    clock=np.arange(n)*.02
    win=np.hanning(n);win/=win.sum()
    # Estimate the harmonic coefficient of velocity with a tapered window.
    phase=2.*np.pi*freq*np.outer(clock,[2,4,6,8])
    projector=2.*win[:,None]*np.hstack([np.cos(phase),np.sin(phase)])
    def components(x):return (x-x.mean(-1,keepdims=True))@projector
    def rms(x):return np.sqrt(np.mean(x*x,axis=-1))
    v=z['w'][:,:,tail];yaw=h[:,:,tail,2].astype(float)*1e3
    slide=h[:,:,tail,0].astype(float)*1e3
    dt=h[:,:,tail,9].astype('d')
    joints=h[:,:,tail,12:28].astype('d').mean(2)**.5
    gyro=np.linalg.norm(h[:,:,tail,6:8].astype('d'),axis=-1)
    z.update(harm=components(v),torsion=components(yaw),cross=components(slide),
          fluct=v.std(-1),heading=yaw.std(-1),surge=slide.std(-1),torque=joints,
          cruise=rms(dt)*1e3,angular=rms(gyro)*1e3,steady=v.mean(-1))
    # Average the last two whole gait cycles to suppress phase dependence.
    k=min(int(round(100./freq)),n//2)
    for name in ('path','degrees'):
        x=z[name]
        z[name+'_last']=x[:,:,-k:].mean(-1)
        z[name+'_trend']=(x[:,:,-k:].mean(-1)-x[:,:,-2*k:-k].mean(-1))*50./k
    return z

def metrics(t):
    p,brief=base_metrics(t)
    pos=lambda x:np.maximum(0.,x)
    avg=lambda x:.58*x.mean(1)+.22*x.max(1)+.2*x[:,:3].mean(1)
    base=lambda x:x-x[2:3]
    delta=lambda k:base(t[k])
    exceed=lambda k,e=0.:pos(delta(k)-e)
    harmonic=lambda x:np.linalg.norm(x,axis=-1)
    rhythm=harmonic(t['harm']);turn=harmonic(t['torsion'])
    gait=avg(165.*delta('fluct')+52.*base(rhythm)+13.*delta('heading')+9.*base(turn)+18.*delta('surge'))
    gait+=avg(32.*delta('cruise')+28.*delta('angular')+27.*exceed('heading',.5))
    entry=avg(20.*pos(t['ten'][2:3].min(-1)-t['ten'].min(-1)-.45)+13.*pos(4.-t['ten'].min(-1)))
    entry+=avg(76.*pos(abs(t['steady']-50.)-abs(t['steady'][2:3]-50.)-.22))
    # The mean and slope of chassis orientation near the end both affect
    # long distance crossing error. Match them at each paired latency.
    track=avg(247.*abs(delta('degrees_last')[:,:3])+112.*abs(delta('degrees_trend')[:,:3]))
    track+=avg(43.*abs(delta('path_last')[:,:3])+42.*abs(delta('path_trend')[:,:3]))
    rise=delta('torque')
    more=pos(rise-np.tile([.012,.012,.012,.00064],4))
    heat=avg(883.*delta('hr')+6350.*delta('fr')+1310.*delta('net')+
          485.*more.sum(2)+5440.*more[:,:,3::4].sum(2)+7560.*exceed('fr',.00018))
    cost=p*np.array([[1.,.57,.29,.57]])+np.column_stack([entry,gait,track,heat])
    assert np.isfinite(cost).all()
    return cost-cost[2:3],np.column_stack([brief,t['fluct'].mean(1),rhythm.mean(1),t['heading'].mean(1),
                  t['path_trend'][:,:3].mean(1),t['degrees_trend'][:,:3].mean(1)])
def directions(t,anchor):
    n=len(t['w']);blocks=[]
    dif=lambda k:t[k]-anchor[k][2:3]
    pos=lambda x:np.maximum(x,0.)
    limits=np.tile([.032,.042,.036,.0009],4)
    load=(dif('torque')+np.tile([.002,.003,.001,.00021],4))/limits
    moments=[t['harm']/.39,t['cross']/1.8,t['torsion']/3.7,
          (t['w'][:,:,100::2]-50.)/17.,pos(10.-t['ten'])/.56,
          (dif('angular')+2.1)/.72,(dif('cruise')+1.55)/.43,
          dif('degrees_last')[:,:3]/.023,dif('degrees_trend')[:,:3]/.024,
          dif('path_last')[:,:3]/.32,dif('path_trend')[:,:3]/.21,
          (t['steady']-50.)/.25,load,
          (dif('fr')+.0012)/.0006,(dif('hr')+.04)/.013,
          (dif('fluct')+1.9)/.22,(dif('heading')+2.1)/.95]
    for z in moments:
        x=z.reshape(n,-1).astype('d')
        J=(x[1::2]-x[2::2])*.5
        bend=.5*(x[1::2]+x[2::2])-x[:1]
        blocks.append((J@J.T,J@x[0],(bend*bend).sum(1)))
    for mode in [
            [1.5,.46,.56,.8,.82,8.,5.,22.,24.,16.,15.,6.,3.,4.,4.,10.,12.],
            [2.9,.36,.64,1.1,.64,3.,3.,8.,7.,4.,4.,3.,.9,2.,1.,16.,9.],
            [.88,.23,.38,.51,.91,5.,7.,7.,7.,6.,5.,4.,8.,47.,18.,8.,5.],
            [.88,.66,.74,.77,.77,8.,9.,61.,74.,42.,45.,20.,5.,12.,8.,7.,6.]]:
        for damp in (.16,1.27):
            dim=len(blocks[0][1])
            H=np.eye(dim)*4.7*damp;g=np.zeros(dim)
            assert len(blocks)==len(mode)
            for (A,b,q),r in zip(blocks,mode):
                H+=r*(A+np.diag(q)*damp)
                g+=r*b
            v=np.linalg.solve(H,-g)
            v/=max(1.,np.linalg.norm(v)/3.1)
            for scale in (.39,1.13,2.42):yield v*scale

def betas(gen,epoch,dim):
    # Two cycles of support per gait period, then first and third harmonic
    # changes to compensate for left-to-right asymmetry.
    if epoch%3<2:
        which=[2,4]if epoch%3==0 else [1,3]
        for field in range(6):
            for j in which:
                for k in (0,1):yield np.eye(dim)[8*field+2*(j-1)+k]
    else:yield from np.linalg.qr(gen.normal(size=(dim,24)))[0].T
def run(a):
    tic=time.monotonic();folder=P/('stage'+a.name[:3]);root=folder/a.name
    root.mkdir(exist_ok=False,parents=True)
    path=P/'staged81/d81a.json';d=read(path);assert d['keys']==list(KEYS)
    ref=np.array([x['values']for x in d['options']],'f')
    control=ref[[0,1,12,2]]
    freq=float(control[2,KEYS.index('freq')])
    seed=ref[a.parent]
    labels,ix,step,limits=geometry()
    cases=rig.settings(a.soil,draws=28)
    first=[0,1,2,19,36,30]
    later=[0,1,2,5,8,10,13,*range(15,43)]
    if a.smoke:first=[0,1,2];later=first
    save(root/'plan.json',dict(settings=vars(a),labels=labels,scales=step.tolist(),cases=cases,
        early=first,final=later,source=digest(path),script=digest(Path(__file__)),
        simulation=digest(Path(rig.__file__)),control=digest(Path('s10/control.py'))))
    weights=np.array([[1.,1.,1.,1.],[1.,2.6,.73,1.25],[1.,.65,.9,3.4],
                    [1.,1.08,2.45,.96],[2.6,1.,.63,1.]])
    records={}
    gen=np.random.default_rng(a.seed)
    def select(table,cost,k):
        for i in np.argsort(cost@weights.T,axis=0)[:8].ravel():
            row=table[i]
            if np.any((control==row).all(1)):continue
            if row.tobytes()not in records:records[row.tobytes()]=(row,cost[i],[k,int(i)])
    def test(tab):
        return signals(rig.batch(pool,tab,1,first,a.ticks),freq)
    center=seed.copy()
    with mp.get_context('fork').Pool(a.workers,initializer=rig.start,initargs=(cases,))as pool:
        base=test(control)
        print('controls',np.round(metrics(base)[1],3).tolist(),round(time.monotonic()-tic,1),flush=True)
        for epoch in range(a.epochs):
            r=[.72,.63,1.21,.4,.44,.58][epoch%6]
            def row(delta):
                v=center.copy()
                v[ix]=np.clip(center[ix].astype('d')+delta*step*r,*limits)
                return v
            dim=len(ix)
            basis=np.asarray(list(betas(gen,epoch,dim)))
            if a.smoke:basis=basis[:6]
            probes=np.stack([center,*[row(e*sign)for e in basis for sign in (1.,-1.)]])
            a1=test(probes)
            updates=np.stack([row(v@basis)for v in directions(a1,base)])
            if a.smoke:updates=updates[1::3]
            a2=test(updates)
            whole={k:np.concatenate([base[k],a1[k],a2[k]],axis=0)for k in base}
            table=np.concatenate([control,probes,updates])
            cost,values=metrics(whole)
            select(table,cost,epoch)
            pick=int(np.argmin((cost@weights[[0,1,2,4][epoch%4]])[2:]))+2
            center=table[pick].copy()
            np.savez_compressed(root/f'epoch-{epoch}.npz',values=table,cost=cost,metrics=values)
            print('epoch',epoch,pick,*np.round(values[pick],4),round(time.monotonic()-tic,1),flush=True)
        saved=list(records.values())
        order=list(dict.fromkeys(np.argsort(np.stack([s[1]for s in saved])@weights.T,axis=0).ravel()))[:a.n]
        assert len(order)>=min(5,a.n)
        bank=np.concatenate([control,np.stack([saved[i][0]for i in order])])
        origins=[['reference',i]for i in [0,1,12,2]]+[saved[i][2]for i in order]
        raw=batch(pool,bank,a,later,320 if a.smoke else 600)
        summary,cost=evaluate(raw,1)
    np.savez_compressed(root/'final.npz',values=bank,h=raw,cost=cost,**summary)
    entries=[]
    for i,x in enumerate(bank):
        entries.append(dict(values=x.tolist(),axis=1,meta=dict(name=a.name+':'+str(i),origin=origins[i])))
        print(i,*[round(float(summary[k][i]),5)for k in ('score','pos','min200','min1','sd','drift','gyro','fr','hr','entry')])
    dest=folder/(a.name+'.json')
    save(dest,dict(keys=list(KEYS),options=entries,fit=digest(root/'final.npz'),plan=digest(root/'plan.json')))
    print(dest,digest(dest),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--axis',type=int,default=1,choices=[1])
    p.add_argument('--smoke',action='store_true')
    for k,n in dict(seed=635714,soil=5190736,epochs=6,n=16,ticks=284,workers=7,parent=12).items():
        p.add_argument('--'+k,type=int,default=n)
    run(p.parse_args())
