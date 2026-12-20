"""Train forward travel over a longer interval and constrain rolling joint loads.

The fitting set contains only the nominal SDK delay. Replay additional
delays and independent contact settings separately for evaluation.
"""
from pathlib import Path
import argparse,time,multiprocessing as mp
import numpy as np
from scipy.optimize import minimize
from . import lineD38 as rig
from .trimD29 import bounds
from .boundC66 import sha,read,path,KEYS
from .rollD35 import save
def start(sec):
    global effort,seconds
    seconds=sec
    rig.initialize(rig.ENG,None)
    effort={}
def rolling(x,m):
    c=np.vstack([np.zeros_like(x[:1]),x.cumsum(0)])
    return np.sqrt(np.maximum(0.,(c[m:]-c[:-m])/m))
def trial(item):
    i,d,source,row=item
    n=seconds*50
    if d not in effort:
        p=rig.ROOT/f'sb75af-60-{d}'/'physical_x-official.npz'
        with np.load(p)as a:
            x=(a['torque'][:n].astype('d')**2).mean(1)
        effort[d]=[rolling(x,k)for k in [250,1000,n]]
    direct,obs=rig.simulate(row,d,seconds)
    pose=direct['poses'].astype('d');tau=direct['torque'].astype('d')
    load=(tau*tau).mean(1)
    if source is not None:
        f=rig.P/'staged12'/'e16l'/f'{source}-{d}.npz'
        with np.load(f)as z:
            for k,arr in [('load',load),('commands',direct['commands']),('h',pose)]:
                np.testing.assert_array_equal(z[k][:len(arr)],arr)
    shifts=np.stack([(rolling(load,m)-base).max(0)for m,base in zip([250,1000,n],effort[d])])
    a=np.unwrap(pose[:,3]);a-=a[0]
    p=pose[:,0]+1j*pose[:,1]
    p=(p-p[0])*np.exp(-1j*pose[0,3])
    y=p.imag*1000.;angle=np.rad2deg(a)
    v=np.real(np.diff(p)*50000.*np.exp(-.5j*(a[1:]+a[:-1])))
    c=np.r_[0.,v.cumsum()]
    minimum=lambda k:((c[k:]-c[:-k])/k).min()
    gy=np.sqrt(np.mean(np.sum(obs[100:,:2].astype('d')**2,axis=1)))*4000.
    leg=np.sqrt(np.mean(np.sum(np.diff(direct['commands'][100:,1].astype('d')[:,np.arange(16)%4!=3],axis=0)**2,axis=1)))*1000.
    stat=np.array([abs(y).max(),abs(angle).max(),y[-1],angle[-1],gy,leg,np.sqrt(load.mean()),
                   shifts[0].max(),shifts[1].max(),shifts[2].max(),minimum(10),minimum(50),v.mean(),v[100:].std()])
    return i,d,dict(heat=shifts,y=y[::10],angle=angle[::10],stat=stat)
def evaluate(pool,bank,controls=None):
    jobs=[(i,d,None if controls is None else controls[i],x)for i,x in enumerate(bank)for d in (0,)]
    table={}
    for i,d,out in pool.imap_unordered(trial,jobs):
        for k,z in out.items():
            if k not in table:table[k]=np.empty((len(bank),1,*z.shape),'d')
            table[k][i,d//4]=z
    assert all(np.isfinite(x).all()for x in table.values())
    return table
def feature(t,ref):
    u=t['stat'];r=ref['stat'][1:2]
    shape=len(u)
    # Phase error at 5, 9 and 15 seconds, then the final third of the run.
    angles=t['angle'];q=t['y']
    mark=[5,10,20,34,52,76,100,124,-90,-45,-10,-1]
    def pack(x):return x.reshape(shape,-1)
    # Signed outputs are kept until after the linearization. Every row is
    # an independent measured inequality, including the current direction.
    records=[]
    def add(group,tensor,limits,mul):
        values=np.broadcast_to(mul,np.shape(tensor))*(tensor-limits)
        records.append((group,pack(values)))
    add(0,t['heat'][:,:,0],-.00016,1550.)
    add(0,t['heat'][:,:,1],-.00031,1250.)
    add(0,t['heat'][:,:,2],-.00023,620.)
    add(1,u[:,:,[4,5,6,13]],r[:,:,[4,5,6,13]],np.array([145.,49.,186.,103.]))
    add(1,-u[:,:,[10,11]],np.array([-9.7,-39.5]),np.array([8.,11.]))
    add(1,u[:,:,12],50.08,8.)
    add(1,-u[:,:,12],-49.98,7.)
    add(1,np.abs(angles[:,:,mark]),1.46,44.)
    add(2,angles[:,:,mark],.0,np.array([.88,1.7,2.,2.,2.,2.,2.,3.6,4.8,5.9,7.9,14.]))
    add(2,q[:,:,mark],.0,np.array([.14,.17,.19,.19,.19,.19,.19,.22,.25,.28,.29,.31]))
    add(3,u[:,:,6],r[:,:,6]-.012,600.)
    add(3,u[:,:,13],r[:,:,13]-.017,77.)
    size=np.bincount([g for g,x in records],weights=[x.shape[1]for g,x in records]).astype(int)
    return np.concatenate([x for g,x in records],1),size
def cost(t,ref):
    a=t['stat'];z=t['heat']
    f,s=feature(t,ref)
    bits=np.split(f,np.cumsum(s)[:-1],1)
    risk=np.maximum(bits[0],0.)
    burden=2.5*risk.sum(1)+9.*risk.max(1)+.16*(risk*risk).sum(1)
    gait=np.maximum(bits[1],0.)
    care=np.maximum(bits[3],0.)
    path=np.sqrt((bits[2]**2).sum(1))
    travel=3.6*path+1.75*a[:,:,0].max(1)+5.5*a[:,:,1].max(1)+55.*abs(a[:,:,3]).max(1)
    travel+=17.*np.maximum(0.,a[:,:,0].max(1)-34.)+80.*np.maximum(0.,abs(a[:,:,3]).max(1)-.187)
    burden+=6500.*np.maximum(0.,z[:,:,0].max((1,2))-.00315)
    total=np.column_stack([burden,travel,2.*gait.sum(1)+4.*gait.max(1),care.sum(1)])
    return total,np.stack([a[:,:,0].max(1),a[:,:,1].max(1),abs(a[:,:,3]).mean(1),a[:,:,4].mean(1),a[:,:,5].mean(1),
            a[:,:,6].mean(1),z[:,:,0].max((1,2)),z[:,:,1].max((1,2)),a[:,:,10].min(1),a[:,:,11].min(1)],1)
def propose(t,ref,X,reg):
    # Iteratively projected least squares in a local subspace. Penalize
    # positive excesses without biasing the fit toward unloaded motors.
    n=len(X)//2
    data,size=feature(t,ref)
    mid=data[0]
    J=(data[1:n+1]-data[n+1:])*.5
    nonlinear=(data[1:n+1]+data[n+1:])*.5-mid
    signed=np.repeat([False,False,True,False],size)
    trust=np.where(signed[None],nonlinear,
       .5*(np.maximum(0.,data[1:n+1])+np.maximum(0.,data[n+1:]))-np.maximum(0.,mid))
    for weights in [[1.,1.1,1.,.04],[.43,1.,1.8,.012],[1.98,1.52,.57,.06],[.87,2.9,1.,.62]]:
        w=np.repeat(weights,size)
        for mu in (.021,.31):
            penalty=reg*mu+mu*np.sum(w*trust**2,axis=1)
            def score(move):
                q=mid+move@J
                residual=np.where(signed,q,np.maximum(0.,q))
                p=w*residual
                return .5*(p@residual+penalty@np.square(move)),J@p+penalty*move
            z=minimize(score,np.zeros(n),jac=True,bounds=[(-3.,3.)]*n,method='L-BFGS-B',options={'maxiter':90})
            assert np.isfinite(z.x).all()
            shift=z.x/max(1.,np.linalg.norm(z.x)/4.2)
            for scale in [.35,.82,1.24]:yield scale*(shift@X[:n])
def run(a):
    tic=time.monotonic()
    src=path('e16a');table=read(src)
    assert table['keys']==list(KEYS)and 20<=a.seconds<=60
    ctrl=[0,1,4,5];values=np.array([table['options'][i]['values']for i in ctrl],'f')
    ix,step,lo,hi=bounds()
    from .boundC66 import CONFIG
    additional=[j for j,k in enumerate(KEYS)if k.startswith(('trim_fl_','trim_fr_','trim_hl_','trim_hr_')) and j not in ix]
    assert len(additional)==12
    ix=np.r_[ix,additional];step=np.r_[step,np.full(len(additional),.116)]
    lo,hi=np.array([CONFIG[KEYS[k]][:2]for k in ix]).T
    scale=dict(glide_steer_early=.009,glide_steer_mid=.009,narrow_steer=.006,
      drive_entry=.011,line_cap=.0068,line_entry=.0024,line_hold=.0012,
      line_damp=.22,line_gain=.37,line_marker=.00043,line_start=.083,track_trim=.0000034,drive_steer=.00023)
    step=np.array([scale.get(KEYS[k],v*.54)for k,v in zip(ix,step)])
    lo=np.where(lo.astype('f').astype('d')<lo,np.nextafter(lo.astype('f'),np.float32(np.inf)),lo)
    hi=np.where(hi.astype('f').astype('d')>hi,np.nextafter(hi.astype('f'),np.float32(-np.inf)),hi)
    root=path(a.name).with_suffix('');root.mkdir(parents=True)
    save(root/'plan.json',dict(settings=vars(a),script=sha(Path(__file__)),runner=sha(Path(rig.__file__)),
         source=sha(src),ctrl=ctrl,engine=sha(rig.ENG/'model.so'),
         reference=[sha(rig.ROOT/f'sb75af-60-{d}'/'physical_x-official.npz')for d in (0,4,8)]))
    weights=np.array([[1.,1.,1.,1.],[.46,1.62,1.,1.48],[1.62,.58,.87,.28],[1.23,.77,.67,3.3]])
    rng=np.random.default_rng(a.seed)
    with mp.get_context('fork').Pool(a.workers,initializer=start,initargs=(a.seconds,))as pool:
        reference=evaluate(pool,values,ctrl)
        c,s=cost(reference,reference)
        for j,k in enumerate(ctrl):print('parent',k,*s[j].round(5),round(c[j].sum(),2),flush=True)
        center=values[2].copy()
        ci=KEYS.index('line_cap');center[ci]=.026
        for tag in ['line_gain','line_hold','line_entry','line_start','line_damp','line_marker','track_trim']:
            k=KEYS.index(tag)
            center[k]=values[1,k]
        people={}
        for g in range(a.gens):
            width=a.width
            radius=[.62,.44,.64,.35,.24,.36,.21][g%7]
            basis=np.linalg.qr(rng.normal(size=(len(step),width)))[0].T
            if g%3==0:
                active=np.array([j for j,k in enumerate(ix)if KEYS[k].startswith(('narrow_','line_','drive_','glide_steer'))])
                basis[:len(active)]=np.eye(len(step))[active][:width]
            if g%3==1:
                active=[j for j,k in enumerate(ix)if KEYS[k].startswith('trim_')]
                basis[:min(width,len(active))]=np.eye(len(ix))[active[:width]]
            basis*=radius*1.8
            X=np.vstack([basis,-basis])
            def row(r):
                v=center.copy()
                v[ix]=np.clip(center[ix].astype('d')+r*step,lo,hi)
                return v
            before=np.stack([center,*[row(v)for v in X]])
            t=evaluate(pool,before)
            update=np.stack([row(v)for v in propose(t,reference,X,2.9)])
            if a.width<9:update=update[::6]
            more=evaluate(pool,update)
            allx=np.vstack([before,update]);h={k:np.concatenate([t[k],more[k]])for k in t}
            C,S=cost(h,reference)
            ranks=np.argsort(C@weights.T,axis=0)
            idx=int(ranks[0,g%4])
            center=allx[idx].copy()
            for k in ranks[:5].ravel():
                v=allx[k]
                if not (v==values).all(1).any():people.setdefault(v.tobytes(),(v,C[k],S[k],[g,int(k)]))
            np.savez_compressed(root/f'epoch-{g}.npz',values=allx,cost=C,metrics=S,**h)
            print('epoch',g,idx,*S[idx].round(5),round(C[idx].sum(),2),round(time.monotonic()-tic,1),flush=True)
    cand=list(people.values())
    order=np.argsort(np.stack([p[1]for p in cand])@weights.T,axis=0)
    chosen=list(dict.fromkeys(order.ravel().tolist()))[:a.final]
    opts=[]
    for j,v in enumerate(values):
        opts.append(dict(axis=0,values=v.tolist(),meta=dict(name=a.name+':'+str(j),parent=ctrl[j])))
    for i in chosen:
        v,c,s,idx=cand[i]
        print('chosen',len(opts),idx,*s.round(5),flush=True)
        opts.append(dict(axis=0,values=v.tolist(),meta=dict(name=a.name+':'+str(len(opts)),origin=idx,metrics=s.tolist())))
    save(path(a.name),dict(keys=list(KEYS),options=opts,source=sha(root/'plan.json'),fit=[sha(root/f'epoch-{g}.npz')for g in range(a.gens)]))
    print('done',len(opts),sha(path(a.name)),round(time.monotonic()-tic,1))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    for k,x in dict(seed=869402,workers=5,gens=7,width=20,seconds=60,final=14).items():p.add_argument('--'+k,type=int,default=x)
    run(p.parse_args())
