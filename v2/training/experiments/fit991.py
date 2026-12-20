"""Fit the lateral change in stance from standing and seated starts.

Use identical control parameters for each start, without giving the policy
a pose label. Command reversal, angular motion, cross-track displacement
and motor loads contribute to a single constrained objective.
"""
import argparse, multiprocessing as mp, time
from pathlib import Path
import numpy as np
import torch
from s10.control import KEYS,RIM_ENTRY_INITIAL,RIM_ENTRY_END,EFFORT_KNOTS
from .eval414 import matrix
from .joint415 import Pool
from .sweep981 import engine_for
from .grip708 import measure
from .timed705 import suite,Packets
from .seed640 import link,read,save,P,sha
from .episodes947 import loadparams

K=EFFORT_KNOTS
FIELDS=['mean','x_peak','yaw_peak','x_rms','yaw_rms','dx_end','yaw_end','early',
        'slowest','weak','one','back','sd','gyro','jerk','motor','tilt','late','turn_rms','peak_lag','lag','peak_speed','early_sd']
def index(name):
    return KEYS.index('rim_entry_'+name)

def template(code):
    name,row=code.split(':')
    f=P/('stage'+name[:3])/(name+'.json')
    return matrix(read(f))[int(row)],sha(f)

def edit(base,c,a):
    v=base.copy()
    v[index('gain')]=1.
    if a.refine:
        v[RIM_ENTRY_INITIAL:RIM_ENTRY_END]=c.reshape(-1)
        return v
    v[index('width')]=a.width
    v[index('unload')]=a.unload
    v[index('couple')]=a.couple
    v[index('watch')]=a.watch
    v[index('minimum')]=a.minimum
    v[index('cap')]=a.limit
    v[RIM_ENTRY_INITIAL:RIM_ENTRY_END]=c.reshape(-1)
    return v

def setup(engine,a,base):
    global cfg,net,vector,trials,observed
    torch.set_num_threads(1)
    link.initialize(engine,{})
    cfg=a;vector=base;net=engine
    trials={};observed={}

def direct(par,oracle=None):
    from . import lateral411 as lat
    if 'flat' not in observed:
        start,_=lat.context('flat')
        observed['flat']=start
    sim=observed['flat'].batch([0],1)
    sim.obs[:,7]=cfg.command
    u={'obs':sim.obs,'par':par[None]}
    h=np.empty((cfg.ticks,28),'f')
    for i in range(cfg.ticks):
        y=link.engine.run(None,u)[0]
        if oracle is not None and (i<8 or i%29==0):
            true=oracle.run(None,{'obs':sim.obs})[0]
            np.testing.assert_array_equal(y,true,err_msg='standing action '+str(i))
        h[i]=sim.step(y)[0,:28]
    theta=np.r_[0.,np.cumsum(h[:,2].astype(float))*.02]
    r=np.r_[0.,np.cumsum((h[:,0].astype(float)+1j*h[:,1])*np.exp(.5j*(theta[1:]+theta[:-1]))*.02)]
    return dict(pose=np.stack((r.real,r.imag,theta*0.,theta),1),summary=h)

def replay(name,path):
    if name=='flat':return direct(path)
    if name not in trials:
        case=suite.scenarios(30,899071)[name]
        trials[name]=Packets(case,cfg.command,cfg.ticks)
    return trials[name].run(path)

def features(d,target):
    h=(d['summary']if 'summary'in d else measure(d)).astype('d')
    p=d['pose']
    theta=np.unwrap(p[:,3])-p[0,3]
    X=((p[:,0]-p[0,0])+1j*(p[:,1]-p[0,1]))*np.exp(-1j*p[0,3])
    y=h[:,1]*1000.
    x=X.real*1000.
    angle=np.rad2deg(theta)
    v=np.r_[0.,y.cumsum()]
    def low(q):return ((v[q:]-v[:-q])/q).min()
    def mag(a):return np.sqrt((a*a).mean())
    def amp(a):return np.sqrt((a*a).sum(1).mean())
    lag=(y-target*1e3).cumsum()*.02
    u=np.r_[y.mean(),abs(x).max(),abs(angle).max(),mag(x),mag(angle),
        x[-42:].mean(),angle[-42:].mean(),y[:50].mean(),y.min(),low(10),low(50),
        -np.minimum(0.,y).sum()*.02,y.std(),amp(h[:,6:8])*1e3,mag(h[:,9])*1e3,
        np.sqrt(h[:,12:].mean()),np.hypot(h[:,4],h[:,5]).max()*57.29578,
        y[-50:].mean(),mag(h[:,2])*1e3,
        abs(lag).max(),lag[-42:].mean(),y.max(),y[:140].std(),np.sqrt(h[:,12:].mean(0))]
    if len(u)!=len(FIELDS)+16 or not np.isfinite(u).all():raise ValueError('measurements')
    # Use the same coordinates throughout the episode. Trim to one
    # sample per 80 ms for a stable, low-dimensional local fit.
    residual=np.r_[x[3::4]*.35,angle[3::4]*3.,(y[2::4]-target*1000.)*.029,
                   h[2::4,2]*5.,x[-42:].mean(),angle[-42:].mean()*6.]
    return u,residual

def worker(job):
    i,j,params=job
    data=replay(cfg.scenes[j],params)
    u,r=features(data,cfg.command)
    return i,j,u,r

def validate(a,engine,base):
    setup(engine,a,base)
    root=P/'stage302'/'extended'
    stock=Path('models/s967af.json')
    p=loadparams(stock)['slow' if a.command==.025 else 'y']
    name='dds_y' if a.command==.025 else 'physical_y'
    refs={}
    try:
        import baseline as b
        oracle=b.policy_session(stock.with_suffix('.onnx'))
        z=direct(p,oracle)
        refs['flat']=sha(stock.with_suffix('.onnx'))
        print('verified standing',len(z['summary']),flush=True)
        for label,delay in [('nominal',0),('fixed4',4),('fixed8',8)]:
            d=replay(label,p)
            f=root/('s967af-60-'+str(delay))/(name+'-candidate.npz')
            with np.load(f,allow_pickle=False)as z:
                for k,v in [('poses','pose'),('commands','cmd'),('torque','tau')]:
                    np.testing.assert_array_equal(z[k][:len(d[v])],d[v],err_msg=label+'-'+k)
            refs[label]=sha(f)
            print('verified',label,name,a.ticks,flush=True)
    finally:
        for case in trials.values():case.close()
        trials.clear()
    return refs

def batch(pool,params,scenes):
    jobs=[(i,j,p)for i,p in enumerate(params)for j in range(len(scenes))]
    data=sorted(pool.imap_unordered(worker,jobs),key=lambda z:(z[0],z[1]))
    return tuple(np.stack([z[n]for z in data]).reshape(len(params),len(scenes),-1)for n in (2,3))

def loss(u,ref,target,a):
    goal=target*1e3
    def rise(x):return x.clip(min=0.)
    # Include peak movement and end offsets. Apply a constraint in
    # each episode so the easiest seated starts cannot hide a reversal.
    total=.76*u[:,:,1]+12.*u[:,:,2]+.47*u[:,:,3]+6.*u[:,:,4]
    total+=.52*abs(u[:,:,5])+1.6*abs(u[:,:,6])+.56*abs(u[:,:,0]-goal)
    total+=.22*abs(u[:,:,7]-goal)+.092*u[:,:,12]+.017*u[:,:,18]
    total+=.15*u[:,:,13]+.12*u[:,:,14]+3.*u[:,:,15]+.39*u[:,:,16]
    total+=a.yaw*rise(u[:,:,2]-.61)+.46*rise(u[:,:,1]-5.)
    total+=a.travel*(1.1*rise(.45*goal-u[:,:,9])+.77*rise(.838*goal-u[:,:,10]))
    total+=a.travel*(2.65*rise(.088*goal-u[:,:,8])+6.3*u[:,:,11]+10.*rise(-u[:,:,8]))
    total+=a.travel*(.29*rise(u[:,:,19]-5.)+.37*abs(u[:,:,20])+.08*u[:,:,22])
    total+=a.soft*(.76*rise(u[:,:,13]-ref[:,13])+.66*rise(u[:,:,14]-ref[:,14]))
    total+=a.soft*(.24*rise(u[:,:,18]-ref[:,18])+.54*rise(u[:,:,12]-ref[:,12]))
    total+=a.soft*.14*rise(u[:,:,21]-ref[:,21])
    t=u[:,:,len(FIELDS):]-ref[:,len(FIELDS):]
    total+=a.heat*(14.*rise(t).mean(2)+18.*rise(t.max(2))+25.*rise(t[:,:,7]))
    total+=a.heat*(10.*rise(t[:,:,12])+5.*rise(t[:,:,0]+t[:,:,8]))
    # Achieve the same thresholds on both rest poses.
    return total.mean(1)+a.worst*total.max(1)+.33*total[:,a.scenes.index('flat')]

def prior(controls):
    return .26*(controls**2).mean((1,2))/.001+.17*(np.diff(controls,axis=2)**2).mean((1,2))/.0004

def proposals(best,rng,sigma,pairs):
    # Blend several scales of smooth paired perturbations. Symmetric
    # directions support a local linear least-squares update as well.
    p=np.linspace(0.,1.,K)
    n=rng.choice([6,10,15,23,32],size=pairs)
    x=np.stack([np.stack([np.interp(p,np.linspace(0.,1.,m),rng.standard_normal(m))
             for i in range(2)]) for m in n])
    return x*np.array([1.,.56])[None,:,None]*sigma

def local_path(paths,r,scale):
    half=len(paths)//2
    e=np.diff(paths.reshape(half,2,-1),axis=1)[:,0,:]/2.
    g=np.diff(r.reshape(half,2,-1),axis=1)[:,0,:]/2.
    anchor=r.mean(0).reshape(-1)
    gram=g@g.T
    reg=.37*np.trace(gram)/max(half,1)+1.e-6
    weights=np.linalg.solve(gram+reg*np.eye(half),-(g@anchor))
    d=(weights@e).reshape(2,K)
    return d*min(1.,scale/max(1.e-6,np.std(d)))

def fit(a):
    tic=time.monotonic()
    torch.set_num_threads(1)
    engine=engine_for(a)
    parent,source=template(a.parent)
    if not .035<=a.limit<=.17 or not .0<=a.unload<=.41:raise ValueError('bounds')
    folder=P/'stage991'/a.name
    folder.mkdir(parents=True)
    code=sha(Path(__file__))
    refs=validate(a,engine,parent)
    settings=dict(script=code,source=source,engine=sha(engine/'model.so'),sdk=refs,config=vars(a),
                  fields=FIELDS)
    save(folder/'recipe.json',settings)
    bank=Pool(P/'s554b.json')
    bank.add(parent,source=a.parent)
    rng=np.random.default_rng(a.seed)
    if 'flat' not in a.scenes or len(set(a.scenes))!=len(a.scenes):raise ValueError('standing start required')
    if a.refine and parent[index('gain')]!=1.:raise ValueError('refinement requires an active profile')
    best=parent[RIM_ENTRY_INITIAL:RIM_ENTRY_END].reshape(2,K).astype(float).copy()
    direction=np.zeros_like(best)
    with mp.get_context('fork').Pool(a.workers,initializer=setup,initargs=(engine,a,parent))as pool:
        control,base_signal=batch(pool,[parent],a.scenes)
        reference=control[0]
        initial=float(loss(control,reference,a.command,a)[0]+prior(best[None])[0])
        score=initial
        print('control',a.parent,round(score,4),'peak',reference[:,1:3].round(3).tolist(),flush=True)
        for i in range(a.gens):
            frac=i/max(1,a.gens-1)
            sigma=a.scale*(.24+.76*(1.-frac)**1.3)
            jumps=proposals(best,rng,sigma,a.pairs)
            siblings=(best+np.stack((-jumps,jumps),axis=1)).reshape(-1,2,K)
            extra=[best+t*direction for t in (.32,.67,1.,1.42)]
            if i==0 and not a.refine:
                for t,path in enumerate(extra):
                    u=np.linspace(0.,1.,K)
                    path[0]=-(.019+.015*t)*np.sin(np.pi*u)
                    path[1]=(.01+.005*t)*np.sin(2.*np.pi*(2.+t%2)*u)
            trial=np.concatenate([siblings,extra]).clip(-.14,.14)
            params=[edit(parent,v,a)for v in trial]
            if np.any(np.array(params)>bank.hi+3.e-5)or np.any(np.array(params)<bank.lo-3.e-5):
                raise ValueError('coefficient range')
            items,r=batch(pool,params,a.scenes)
            costs=loss(items,reference,a.command,a)
            costs+=prior(trial)
            idx=int(costs.argmin())
            delta=local_path(trial[:2*a.pairs],r[:2*a.pairs],sigma*1.4)
            elite=trial[np.argsort(costs)[:max(2,a.pairs//3)]].mean(0)
            point=best
            improved=costs[idx]<score
            if improved:
                best=trial[idx].copy();score=float(costs[idx])
                bank.add(params[idx],source=a.parent,generation=i,rank=idx,objective=score)
            direction=.49*delta+.32*(elite-point)+.19*direction
            if not improved and np.linalg.norm(direction)<sigma:direction=delta
            np.savez_compressed(folder/f'iter-{i:03d}.npz',control=reference,proposals=trial,loss=costs,
                samples=items,winner=idx,best=best,step=direction,score=score,improved=improved)
            u=items[idx]
            print(i,'best %.4f proposed %.4f'%(score,costs[idx]),'updated',int(improved),
                'y/low/x/yaw/gyro/dv',np.round([u[:,0].mean(),u[:,8].min(),u[:,1].max(),
                 u[:,2].max(),u[:,13].mean(),u[:,14].mean()],3).tolist(),
                 'elapsed',round(time.monotonic()-tic,1),flush=True)
    bank.store(folder.parent/(a.name+'.json'),training=settings,initial=initial,best=score)
    print('complete',a.name,len(bank.rows),round(time.monotonic()-tic,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--parent',required=True)
    p.add_argument('--command',type=float,choices=[.025,.05],required=True)
    p.add_argument('--native',default='981a');p.add_argument('--verified',required=True)
    p.add_argument('--audit',default='981g')
    p.add_argument('--ticks',type=int,default=214)
    p.add_argument('--gens',type=int,default=42);p.add_argument('--pairs',type=int,default=10)
    p.add_argument('--scenes',nargs='+',default=['flat','nominal','fixed4','fixed8'])
    p.add_argument('--workers',type=int,default=5);p.add_argument('--seed',type=int,default=982347)
    p.add_argument('--scale',type=float,default=.031);p.add_argument('--heat',type=float,default=1.)
    p.add_argument('--worst',type=float,default=.57);p.add_argument('--width',type=float,default=.0)
    p.add_argument('--unload',type=float,default=.0);p.add_argument('--couple',type=float,default=.66)
    p.add_argument('--watch',type=float,default=.46);p.add_argument('--minimum',type=float,default=.22)
    p.add_argument('--limit',type=float,default=.115)
    p.add_argument('--refine',action='store_true')
    p.add_argument('--yaw',type=float,default=11.)
    p.add_argument('--travel',type=float,default=1.)
    p.add_argument('--soft',type=float,default=1.)
    fit(p.parse_args())
