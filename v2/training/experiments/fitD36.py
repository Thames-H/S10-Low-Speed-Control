"""Identify wheel feedback gains from paired closed-loop SDK disturbances.

The controller sees only the ordinary SDK observation. Simulator torque is
used as training feedback; the controller cannot read the injected noise,
clock, true speed, roll-out identity, or future commands.
"""
from pathlib import Path
import argparse,time,json,multiprocessing as mp
import numpy as np
from . import rollD35 as rig
from .rollD35 import read,P,digest,save,KEYS,CONFIG
from .steerB03 import forward

def poles(axis):
    d=dict(follow_wheel=.176,follow_rate=.073,fr_memory=.108,fr_turn=.127,
        fr_roll=.096,fr_pitch=.132,fr_h_speed=.043,fr_k_speed=.037,
        fr_h_force=.011,fr_k_force=.006,fr_h_delta=.036,fr_k_delta=.027,
        fr_abd=.027,fr_abd_delta=.023,x_center=.095,com=.008)
    if axis==2:
        d.update(w_gain=.028,yaw_w=.037,yaw_d=.006,turn_roll=.0014,spin_trim=.00039,w_wheel=.031)
    else:
        d.update(fr_loaded_pitch=.092,fr_loaded_change=.037,fr_loaded_roll=.061,
           fr_start_pitch=.022,fr_start_knee=.019,fr_start_lean=.052,fr_start_slip=.039,fr_start_free=.038,
           fr_free_slip=.043,fr_free_speed=.083,fr_free_load=.017,axle_loaded=.091,axle_slip=.051,
           axle_front=.055,front_roll_e=.042,front_roll_d=.035,rim_gain=.145,rim_start=.085,
           rim_steady=.065,rim_grade=.096,rim_blend=.088,rim_tilt=.091)
    k=np.array([KEYS.index(s)for s in d])
    a=np.array([CONFIG[key][:2] for key in d],'f')
    return k,np.array(list(d.values())),a[:,0],a[:,1]

def simulate(item):
    i,j,axis,k,n,p=item
    if k not in rig.cache:rig.cache[k]=rig.Plant(rig.conditions[k])
    h,_,o,act,t=rig.cache[k].run(p,axis,n,True)
    return i,j,np.column_stack((h,t[:,:,7].mean(1),t[:,:,7].std(1))).astype('f')
def batch(pool,bank,a,cases,n):
    h=np.empty((len(bank),len(cases),n,30),'f')
    tasks=((i,j,a.axis,k,n,row)for j,k in enumerate(cases)for i,row in enumerate(bank))
    for i,j,z in pool.imap_unordered(simulate,tasks,chunksize=1):
        h[i,j]=z
    assert np.isfinite(h).all()
    return h
def aggregate(x):
    return np.sqrt(np.mean(x**2,axis=-1))
def signals(h,axis):
    rate=h[:,:,:,axis].astype('d')*1000.
    yaw=h[:,:,:,2].astype('d')
    theta=np.cumsum(yaw,axis=2)*.02
    path=np.cumsum(20.*(h[:,:,:,0]+1j*h[:,:,:,1])*np.exp(1j*(theta-.01*yaw)),axis=2)
    side=path.real if axis==1 else abs(path)
    d=forward(rate,10);s=forward(rate,50)
    return rate,theta,path,side,d,s
def evaluate(h,axis):
    rate,theta,path,side,short,sec=signals(h,axis)
    def avg(x):return .56*x.mean(1)+.19*x[:,:3].mean(1)+.25*x.max(1)
    pos=lambda x:np.maximum(0.,x)
    delta=lambda x,r=0.:pos(x-x[1:2]-r)
    load=np.sqrt(np.mean(h[:,:,:,12:28].astype('d'),2))
    roll=np.sqrt(np.mean(load**2,1))
    start=np.sqrt(h[:,:,:100,19].mean(2))
    late=np.sqrt(h[:,:,100:,19].mean(2))
    pressure=load[:,:,7]
    gyro=aggregate(np.linalg.norm(h[:,:,97:,6:8],axis=3))*1.e3
    leg=aggregate(h[:,:,97:,9])*1000.
    sway=np.abs(theta).max(2)*1.e3 if axis==1 else np.abs(path.imag).max(2)
    drift=np.abs(side).max(2)
    step=aggregate(short[:,:,105:]-50.)
    velocity=rate.mean(2)
    tremor=rate[:,:,105:].std(2)
    worst=short.min(2);minimum=sec.min(2);core=short[:,:,100:].min(2)
    peak=h[:,:,:,10].max(2)
    fail=(minimum<=0.)|(h[:,:,:,3].min(2)<.337)|(peak>=21.)|(np.hypot(h[:,:,:,4],h[:,:,:,5]).max(2)>.232)
    goal=28. if axis==1 else 22.
    below=pos(np.minimum(worst[1:2],goal)-worst-1.15)
    guard=avg(36.*pos(4.-worst)+17.*below+23.*pos(20.-minimum)+8.*pos(13.-core)+
            12.*delta(-minimum,1.2)+1.e5*fail)+127.*(worst<=0).sum(1)
    motion=avg(4.2*abs(velocity-50.)+8.0*delta(abs(velocity-50.),.3)+3.5*tremor+
         7.4*delta(tremor,.17)+2.1*step+3.7*delta(step,.21)+2.1*drift+5.1*delta(drift,.63)+
         1.4*sway+3.7*delta(sway,.94))
    motion+=3.2*delta(abs(rate[:,:,110:].mean(2)-50.),.14).max(1)
    gait=avg(1.5*leg+2.4*gyro+3.7*delta(leg,.36)+3.7*delta(gyro,.29))
    gain=1. if axis==2 else 2.6
    front=gain*(5350.*roll[:,7]+1300.*avg(pressure)+930.*avg(start)+1650.*avg(late)+
                 2700.*delta(roll[:,7]) + 1650.*avg(delta(pressure,.00098)))
    other=avg(105.*delta(load,.025).sum(2)+76.*aggregate(load)+98.*load[:,:,12]+
              173.*delta(load[:,:,12],.027)+199.*delta(load[:,:,5],.017))
    other+=205.*delta(roll,.009).sum(1)+166.*roll[:,12]+212.*delta(roll[:,5],.002)
    heat=front+other
    centered=lambda x:x-x[1]
    costs=np.stack([centered(x)for x in [guard,motion,gait,heat,front,other]],1)
    table=dict(speed=velocity.mean(1),pos=(worst>0.).sum(1),min200=worst.min(1),min1=minimum.min(1),
        sd=tremor.mean(1),gyro=gyro.mean(1),leg=leg.mean(1),sway=sway.max(1),drift=drift.max(1),fr=roll[:,7],
        hip=roll[:,5],hr=roll[:,12],full=aggregate(roll),front=front,other=other,
        entry=aggregate(start),late=aggregate(late),guard=guard,form=gait,motion=motion,heat=heat,
        score=costs[:,:4]@np.array([1.,1.23,.87,1.]))
    return table,costs
def fit(h,fraction,axis):
    # Each residual group has physical units and an independent scale.
    speed,theta,path,side,short,sec=signals(h,axis)
    sz=h.shape[0]
    def group(x,w):
        return (np.asarray(x,dtype='d')*w).reshape(sz,-1)/np.sqrt(x[0].size)
    def stay(x):return x-x[0:1]
    wheel=h[:,:,:,28].astype('d')
    rough=h[:,:,:,29].astype('d')
    factor=.022 if axis==1 else .118
    contact=np.concatenate([group(wheel,1./factor),group(rough,1./factor),group(
       np.sqrt(h[:,:,:,19].mean(2)),.8/factor),group(wheel[:,:,:106],.59/factor)],1)
    other=np.sqrt(h[:,:,:,12:28].mean(2))
    nominal=np.concatenate([group(stay(other),1./.129),group(stay(h[:,:,100:,9]),14.),
       group(stay(h[:,:,100:,6:8]),18.),group(stay(speed),.019),group(stay(sec),.065),
       group(stay(short),.044),group(stay(short.min(2)),.043),
       group(stay(side),.094),group(stay(theta if axis==1 else path.imag),7.4 if axis==1 else .084),
       group(stay(speed.mean(2)),.18),group(stay(np.abs(side).max(2)),.074)],1)
    target=np.concatenate([group(speed-50.,.022),group(sec-50.,.086),
        group(short-50.,.048),group(side,.063),group(speed.mean(2)-50.,.21)],1)
    outputs=[]
    for w,goal,lam in [(1.,0.,.25),(.63,.15,.071),(.32,.16,.081),(.21,.22,.015),(.17,0.,.038),(.11,.11,.149),(.057,.1,.028)]:
        z=np.concatenate((contact,w*nominal,goal*target),1)
        J=((z[1::2]-z[2::2])/fraction[:,None])
        step=np.linalg.solve(J@J.T+lam*np.eye(len(J)),-J@z[0])
        outputs.append(step)
    return np.array(outputs)
def show(tab,i):
    return [round(float(tab[k][i]),5)for k in ('score','fr','entry','late','hr','hip','speed','sd','drift','min200','min1','pos')]
def run(a):
    tic=time.monotonic();p=P/('stage'+a.name[:3]);root=p/a.name;root.mkdir(parents=True)
    init=read(Path('models/sd00af.json'))['parameters']
    if a.axis==2:
        old=np.array([init['turn'][k]for k in KEYS],'f')
        q=read(P/'stageb82/b82ah.json')
        trial=old.copy();trial[[KEYS.index(k)for k in q['keys']]]=np.asarray(q['options'][1]['values'],'f')
        reference=trial
    else:
        old=np.array([init['lateral'][k]for k in KEYS],'f')
        q=read(P/'staged03/d03y.json')
        reference=old.copy()
        for k,u in zip(q['keys'],q['options'][2]['values']):
            if not k.startswith(('resume_','rim_relief_','relief_')):reference[KEYS.index(k)]=u
    assert (reference!=old).any()
    base=np.stack([reference,old])
    cols,span,lo,hi=poles(a.axis)
    assert len(cols)==len(set(cols))and np.all(old[cols]>=lo)and np.all(old[cols]<=hi)
    middle=old.copy()
    rows=rig.settings(a.soil,draws=28)
    first=[0,1,2,15,16,18,22,25,28]
    later=[0,1,2,5,8,10,13,*range(15,43)]
    if a.smoke:first=[1,2,0,18];later=first
    info=dict(args=vars(a),cases=rows,labels=[KEYS[j]for j in cols],span=span.tolist(),
        inputs={str(f):digest(f) for f in [Path(__file__),Path(rig.__file__),Path('models/sd00af.json'),
                                    Path('experiments/sensorD31.py'),rig.NET/'model.so']})
    qsource=P/('stageb82/b82ah.json' if a.axis==2 else 'staged03/d03y.json')
    info['inputs'][str(qsource)]=digest(qsource)
    info['inputs']={str(Path(k).relative_to(Path.cwd())) if Path(k).is_absolute()else k:v for k,v in info['inputs'].items()}
    save(root/'plan.json',info)
    prng=np.random.default_rng(a.seed)
    profiles=np.array([[1.,1.23,.87,1.,0,0],[1.,1.14,1.7,0.,.49,1.4],
             [1.,.72,.66,0.,1.65,.98],[1.,1.55,.83,0.,.82,.52],
             [1.,.93,.85,0.,1.,2.8],[1.,.73,.92,0.,2.4,1.76]])
    keep={}
    def log(bank,cost,where,top=4):
        for weight in profiles:
            for pick in np.argsort(cost@weight)[:top]:
                if np.array_equal(bank[pick],old)or np.array_equal(bank[pick],reference):continue
                key=bank[pick].tobytes();v=float(cost[pick]@profiles[0])
                if key not in keep or keep[key][0]>v:keep[key]=(v,bank[pick],where,int(pick),cost[pick])
    with mp.get_context('fork').Pool(a.workers,initializer=rig.start,initargs=(rows,))as pool:
        fixed=batch(pool,base,a,first,a.screen)
        v,c=evaluate(fixed,a.axis)
        for i in (0,1):print('control',i,show(v,i),round(time.monotonic()-tic,1),flush=True)
        np.savez_compressed(root/'anchor.npz',h=fixed,choices=base)
        for epoch in range(a.epochs):
            def row(u):
                z=middle.copy()
                z[cols]=np.clip(z[cols].astype('d')+np.asarray(u)*span,lo,hi)
                return z
            radius=a.width*[1.,.49,1.76,.72,1.04][epoch%5]
            probes=np.repeat(middle[None],2*len(cols)+1,axis=0)
            for j,k in enumerate(cols):
                probes[2*j+1,k]=min(float(hi[j]),middle[k]+radius*span[j])
                probes[2*j+2,k]=max(float(lo[j]),middle[k]-radius*span[j])
            diff=(np.diag(probes[1::2,cols])-np.diag(probes[2::2,cols]))/span
            assert np.all(diff>0)
            h=batch(pool,probes,a,first,a.screen)
            if epoch==0:np.testing.assert_array_equal(h[0],fixed[1])
            steps=fit(h,diff,a.axis)
            proposals=[]
            for step in steps:
                for factor in [.23,.54,.93,1.36]:
                    proposals.append(row(np.clip(step*factor,-.81,.81)))
            for high in [0.,1.]:
                for j in range(10):
                    delta=steps[int(prng.integers(len(steps)))]*prng.uniform(.17,1.08)
                    mask=prng.random(len(delta))<prng.uniform(.065,.57)
                    proposals.append(row(delta*(1.-high)+mask*prng.normal(0.,.18,size=len(delta))))
            moves=np.stack(proposals)
            test=batch(pool,moves,a,first,a.screen)
            bank=np.concatenate([base,probes,moves])
            entire=np.concatenate([fixed,h,test])
            tab,cost=evaluate(entire,a.axis)
            log(bank,cost,epoch)
            w=profiles[[0,2,1,4,0,2,5][epoch%7]]
            j=int(np.argmin(cost@w));middle=bank[j].copy()
            print('epoch',epoch,'pick',j,show(tab,j),round(time.monotonic()-tic,1),flush=True)
            np.savez_compressed(root/f'epoch-{epoch:02d}.npz',bank=bank,steps=steps,cost=cost,**tab)
        candidates=sorted(keep.values(),key=lambda z:z[0])
        order=np.stack([t[-1]for t in candidates])@profiles.T
        best=list(dict.fromkeys(np.argsort(order,axis=0).ravel().tolist()))[:a.final]
        select=np.vstack([base,*[candidates[q][1]for q in best]])
        final=batch(pool,select,a,later,600)
        tab,cost=evaluate(final,a.axis)
    np.savez_compressed(root/'final.npz',values=select,h=final,cost=cost,**tab)
    out=[]
    for i,v in enumerate(select):
        trace=dict(owner='control',row=i)if i<2 else dict(epoch=candidates[best[i-2]][2],index=candidates[best[i-2]][3])
        out.append(dict(axis=a.axis,values=v.tolist(),meta=dict(name=a.name+':'+str(i),source=trace,
               results={k:float(z[i])for k,z in tab.items()})))
        print(i,show(tab,i))
    file=p/(a.name+'.json')
    save(file,dict(keys=list(KEYS),options=out,settings=digest(root/'plan.json'),metrics=digest(root/'final.npz')))
    print('saved',file,digest(file),round(time.monotonic()-tic,1))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--axis',type=int,choices=[1,2],required=True)
    for k,v in dict(epochs=5,workers=5,screen=327,soil=5190736,seed=43617563,final=18).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--width',type=float,default=.0225)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
