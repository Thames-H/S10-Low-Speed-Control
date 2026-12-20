"""Fit the first seconds of a positive low-speed turn under startup disturbances.

Each estimate uses the SDK start sequence, sampled calibration errors and
the observed onboard channels only. Tracking, load and angular-rate
variation are measured after integration. No final test arm is read.
"""
import argparse,time,json,multiprocessing as mp
from pathlib import Path
import numpy as np
from . import rollD35 as rig
from .fitD36 import evaluate,batch
from .rollD35 import read,P,digest,save,KEYS,CONFIG

def geometry():
    d=dict(takeoff_turn=.016,takeoff_duration=.028,takeoff_damp=.021,takeoff_limit=.088,
        takeoff_gain=.325,takeoff_target=.025,takeoff_min=.041,takeoff_y=.00066,takeoff_bias=.0008,
        entry_steer=.142,entry_speed=.013,entry_twist=.00083,entry_load=.009,entry_diag=.009,
        entry_stroke=.034,entry_soft=.0012,entry_span=.024,pivot_rise=.0012,pivot_push=.018,
        pivot_angle=.013,pivot_twist=.0013,pivot_on=.031,turn_roll=.00029,turn_sway=.00032)
    ix=np.array([KEYS.index(k)for k in d])
    return list(d),ix,np.array(list(d.values())),np.array([CONFIG[k][:2]for k in d]).T
def signals(h):
    w=h[...,2].astype(float)*1e3
    c=np.concatenate((w[...,:1]*0.,w.cumsum(2)),2)
    mean=lambda n:(c[:,:,n:]-c[:,:,:-n])/n
    rms=lambda x:np.sqrt((x*x).mean(-1))
    tau=np.sqrt(np.maximum(h[...,12:28].mean(2),0.))
    t=np.cumsum(.00002*w,axis=2)
    xy=np.cumsum(20.*(h[...,0]+1j*h[...,1])*np.exp(1j*(t-.00001*w)),axis=2)
    return dict(ten=mean(10),five=mean(5),one=mean(50),w=w,gyro=rms(np.hypot(h[...,6],h[...,7]))*1e3,
        dv=rms(h[...,9])*1e3,fr=tau[:,:,7],hr=tau[:,:,12],net=rms(tau),peak=h[...,10].max(2),
        shake=np.rad2deg(np.hypot(h[...,4],h[...,5]).max(2)),drift=abs(xy).max(2))
def metrics(t):
    w=t['w'];u=t['ten'];g=t['five'];f=t['one']
    pos=lambda x:np.maximum(x,0.)
    avg=lambda x:.68*x.mean(1)+.32*x.max(1)
    base=lambda x,eps=0.:avg(pos(x-x[1:2]-eps))
    weak=u.min(2);speed=w.mean(2);one=f.min(2)
    guard=avg(14.*pos(12.-weak)+49.*pos(3.-weak)+8.*pos(29.-one))
    guard+=11.*pos(6.-weak.min(1))+40.*pos(-weak.min(1))+82.*(weak<=0.).sum(1)
    guard+=9.*avg(pos(np.minimum(weak[1:2],20.)-weak-1.))
    drift=t['drift']
    gait=avg(1.9*w.std(2)+2.15*u.std(2)+2.85*t['gyro']+1.86*t['dv']+6.1*t['shake'])
    gait+=4.*base(t['gyro'],.6)+4.*base(t['dv'],.63)+4.*base(w.std(2),.31)
    motion=avg(4.8*abs(speed-50.)+4.*drift+1.1*abs(g-50.).mean(2))
    motion+=6.*base(abs(speed-50.),.3)+10.*base(drift,.29)
    heat=avg(786.*t['fr']+69.*t['hr']+125.*t['net']+3.*t['peak'])
    heat+=2770.*base(t['fr'],.0014)+107.*base(t['hr'],.008)+175.*base(t['net'],.004)
    cost=np.stack([guard,gait,motion,heat],axis=1)
    return cost-cost[1:2],np.stack([weak.min(1),one.min(1),speed.mean(1),w.std(2).mean(1),t['gyro'].mean(1),
              t['dv'].mean(1),t['fr'].mean(1),t['net'].mean(1),drift.max(1)],1)

def directions(t):
    n=len(t['w']);blocks=[]
    for z in [np.maximum(0.,21.-t['ten'])/.29,np.maximum(0.,9.-t['five'])/1.47,
              np.maximum(0.,38.-t['one'])/1.32,(t['ten']-50.)/7.4,(t['w']-50.)/24.,
              (t['fr']-t['fr'][:1]+.009)/.0013,(t['hr']-t['hr'][:1]+.08)/.02,
              t['drift']/1.7,(t['gyro']-t['gyro'][:1]+5.)/1.08,(t['dv']-t['dv'][:1]+6.)/1.26]:
        x=z.reshape(n,-1).astype('d')
        J=(x[1::2]-x[2::2])*.5
        bend=.5*(x[1::2]+x[2::2])-x[:1]
        blocks.append((J@J.T,J@x[0],(bend*bend).sum(1)))
    for mode in [[1.,.21,.6,.5,.27,1.,.94,1.,1.1,1.2],
            [.29,.19,.7,1.7,.61,3.,1.1,.82,1.24,1.28],
            [.33,.18,.21,1.22,.83,.86,.67,1.36,3.3,3.5]]:
        for damp in (.23,1.23):
            n=len(blocks[0][1])
            H=np.eye(n)*4.7*damp;g=np.zeros(n)
            for (A,b,q),r in zip(blocks,mode):
                H+=r*(A+np.diag(q)*damp)
                g+=r*b
            v=np.linalg.solve(H,-g)
            v/=max(1.,np.linalg.norm(v)/2.7)
            for scale in (.31,.73,1.1,1.83):yield v*scale
def run(a):
    tic=time.monotonic();folder=P/('stage'+a.name[:3]);root=folder/a.name
    root.mkdir(exist_ok=False,parents=True)
    path=P/'staged36/d36a.json';d=read(path);assert d['keys']==list(KEYS)
    ref=np.array([x['values']for x in d['options']],'f')
    control=ref[[0,1,2,17]]
    seed=ref[a.parent]
    labels,ix,step,limits=geometry()
    cases=rig.settings(a.soil,draws=28)
    first=[0,2,5,15,19,20,22,26,27,29,30,34,36,37]
    later=[0,1,2,5,8,10,13,*range(15,43)]
    if a.smoke:first=[1,15,20,36];later=first
    save(root/'plan.json',dict(settings=vars(a),labels=labels,scales=step.tolist(),cases=cases,
        early=first,final=later,source=digest(path),script=digest(Path(__file__)),
        simulation=digest(Path(rig.__file__)),control=digest(Path('s10/control.py'))))
    weights=np.array([[1.,1.,1.,1.],[1.,2.6,.73,1.25],[1.,.65,.9,3.4],
                    [1.,1.08,2.45,.96],[2.6,1.,.63,1.]])
    records={}
    def select(table,cost,k):
        for i in np.argsort(cost@weights.T,axis=0)[:8].ravel():
            row=table[i]
            if np.any((control==row).all(1)):continue
            if row.tobytes()not in records:records[row.tobytes()]=(row,cost[i],[k,int(i)])
    def test(tab):
        return signals(rig.batch(pool,tab,2,first,a.ticks))
    center=seed.copy()
    with mp.get_context('fork').Pool(a.workers,initializer=rig.start,initargs=(cases,))as pool:
        base=test(control)
        print('controls',np.round(metrics(base)[1],3).tolist(),round(time.monotonic()-tic,1),flush=True)
        for epoch in range(a.epochs):
            r=[.44,.26,.78,.31,.49][epoch%5]
            def row(delta):
                v=center.copy()
                v[ix]=np.clip(center[ix].astype('d')+delta*step*r,*limits)
                return v
            probes=np.stack([center,*[row(e*sign)for e in np.eye(len(ix))for sign in (1.,-1.)]])
            a1=test(probes)
            updates=np.stack([row(v)for v in directions(a1)])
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
        assert len(order)==a.n
        bank=np.concatenate([control,np.stack([saved[i][0]for i in order])])
        origins=[['reference',i]for i in [0,1,2,17]]+[saved[i][2]for i in order]
        raw=batch(pool,bank,a,later,600)
        summary,cost=evaluate(raw,2)
    np.savez_compressed(root/'final.npz',values=bank,h=raw,cost=cost,**summary)
    entries=[]
    for i,x in enumerate(bank):
        entries.append(dict(values=x.tolist(),axis=2,meta=dict(name=a.name+':'+str(i),origin=origins[i])))
        print(i,*[round(float(summary[k][i]),5)for k in ('score','pos','min200','min1','sd','drift','gyro','fr','hr','entry')])
    dest=folder/(a.name+'.json')
    save(dest,dict(keys=list(KEYS),options=entries,fit=digest(root/'final.npz'),plan=digest(root/'plan.json')))
    print(dest,digest(dest),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--axis',type=int,default=2,choices=[2])
    p.add_argument('--smoke',action='store_true')
    for k,n in dict(soil=5190736,epochs=4,n=18,ticks=83,workers=6,parent=17).items():
        p.add_argument('--'+k,type=int,default=n)
    run(p.parse_args())
