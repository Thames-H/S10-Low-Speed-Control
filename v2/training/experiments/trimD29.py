"""Trim early steering and front-axle loading during slow forward travel.

The paired training runner can only change the positive forward bank.
The SDK and controller receive ordinary sensor and previous-action vectors.
Position, actual joint effort and external motion are cost signals only.
"""
import argparse,json,multiprocessing as mp,time
from pathlib import Path
import numpy as np
import torch
from .trialD28 import rig,env,initialize,checker,read,digest,save,P,NET,KEYS,CONFIG,plans
INDEX=P/'staged16/d16x.json'
SOURCE='sb75af'
def prepare(b,w):
    initialize(b,w)
    rig.AXIS='physical_x'
def task(job):
    row,i,world,values,n=job
    p=values[None]
    if world.startswith('stand'):
        plant,normal,noise=env.sims[world]
        plant.reset()
        plant.obs[0,6:9]=(.05,0.,0.)
        h=np.empty((n,28),'f')
        for t in range(n):
            action=rig.link.engine.run(None,dict(obs=plant.obs+noise[t],par=p))[0]
            z=plant.step(action)
            if z[0,46]:raise ValueError('physics alert')
            h[t]=z[0,:28]
            if normal is not None:h[t,3]=normal@plant.ds[0].qpos[:3]
    else:
        mode=rig.scenarios[world]
        h=rig.runner.run(dict(extra=mode['extra'],wall=mode['wall'][:n]),values)
    return row,i,h
def records(executor,bank,worlds,n):
    jobs=[(row,i,k,par,n)for i,k in enumerate(worlds)for row,par in enumerate(bank)]
    h=np.empty((len(bank),len(worlds),n,28),'d')
    for j,i,r in executor.imap_unordered(task,jobs):h[j,i]=r
    if not np.isfinite(h).all():raise ValueError('non-finite rollout')
    return h
def check(h,names):
    for j,k in enumerate(names):
        if k not in ('0','4','8'):continue
        src=P/'stage302/extended'/f'{SOURCE}-60-{k}'/'physical_x-candidate.npz'
        n=h.shape[2]
        with np.load(src,allow_pickle=False)as data:
            p=data['poses'][:n+1]
            t=data['torque'][:n]
            np.testing.assert_array_equal(h[0,j,:,2],(50.*np.diff(p[:,3])).astype('f'))
            np.testing.assert_allclose(h[0,j,:,12:28],(t**2).mean(1),atol=5e-8,rtol=4e-7)
def bounds():
    # Units for leg trims are the equivalent motor effort. No torque is
    # injected into the simulator, and the rate and target bounds apply.
    d={k:.061 for k in KEYS if k.startswith(('glide_early_','glide_mid_'))}
    d.update(glide_steer_early=.031,glide_steer_mid=.027,narrow_steer=.018,drive_entry=.016,
        narrow_pitch=.092,narrow_diag=.072,narrow_roll=.072,
        narrow_fl=.07,narrow_fr=.07,narrow_hl=.07,narrow_hr=.07,
        line_cap=.005,line_entry=.0026,line_hold=.00095,line_damp=.48,line_gain=.84,
        line_marker=.00062)
    assert len(d)==41,len(d)
    d.update(track_mix=.11,track_trim=.000002,drive_steer=.00021,line_start=.148)
    ix=np.array([KEYS.index(k)for k in d])
    lo,hi=np.array([CONFIG[k][:2]for k in d]).T
    return ix,np.array(list(d.values())),lo,hi
def assess(h):
    b,c,n,m=h.shape
    assert n>=175 and b>1
    v=1e3*h[:,:,:,0]
    u=env.forward(v,10);s=env.forward(v,50)
    z=h[:,:,:,2]
    ang=z.cumsum(2)*.02
    pos=((h[:,:,:,0]+1j*h[:,:,:,1])*20.*np.exp(1j*(ang-.01*z))).cumsum(2)
    heading=np.rad2deg(ang)
    y=pos.imag
    rms=lambda x:np.sqrt(np.mean(x*x,2))
    late=np.sqrt(h[:,:,65:,12:28].mean(2))
    motors=np.sqrt(h[:,:,:,12:28].mean(2))
    rms_total=np.sqrt((motors**2).mean(2))
    gy=1000.*rms(np.linalg.norm(h[:,:,:,6:8],axis=3))
    leg=1000.*rms(h[:,:,:,9])
    omega=z*1000.
    speed=v.mean(2)
    rise=lambda x:np.maximum(0.,x-x[0:1])
    er=rise(motors)
    drift=abs(y).max(2)
    peak=abs(heading).max(2)
    dy=np.mean(omega[:,:,120:],2)
    # The original controller decelerates in yaw only after several
    # seconds. Include a signed heading extrapolation over the next 3 s.
    short=heading[:,:,::10]
    data=[]
    def feature(x,fac=1.):
        g=(fac*x).reshape(b,c,-1)
        data.append(g/np.sqrt(g.shape[-1]))
    feature(short,1.5)
    feature(heading[:,:,-1],1.23)
    feature(y[:,:,::10],.37)
    feature(y[:,:,-1],.34)
    feature(omega[:,:,2:68:3],.014)
    feature(np.maximum(0.,5.-u.min(2)),.38)
    feature(np.maximum(0.,35.-s.min(2)),.24)
    feature(v[:,:,82::7]-50.,.38)
    feature(v.mean(2)-v[0:1].mean(2),1.9)
    feature(leg-leg[:1],1.71)
    feature(gy-gy[:1],1.2)
    feature(motors-motors[:1],5.)
    feature((motors[:,:,5]-motors[:1,:,5])-.027,5.44)
    feature(late[:,:,5]-late[:1,:,5]-.011,3.6)
    ups=er.copy();ups[:,:,5]=np.maximum(0.,ups[:,:,5]-.059)
    feature(ups,12.)
    feature(rms_total-rms_total[:1],24.)
    residual=np.concatenate(data,axis=2)
    raw=(residual**2).sum(2)/2+3.*peak+1.1*drift+1.5*rise(gy)+1.72*rise(leg)+.37*abs(dy)
    danger=(s.min(2)<23.)|(u.min(2)<1.)|(h[:,:,:,3].min(2)<.37)
    raw+=76.*np.maximum(0.,motors[:,:,5]-.99)**2+12000.*danger
    cost=.75*raw.mean(1)+.25*raw.max(1)
    stats=dict(cost=cost,drift=drift.mean(1),maxdrift=drift.max(1),peak=peak.mean(1),end=heading[:,:,-1].mean(1),
        front_y=np.sqrt((motors[:,:,5]**2).mean(1)),rise=ups.max((1,2)),
        loop=dy.mean(1),leg=leg.mean(1),gyro=gy.mean(1),rms=rms_total.mean(1),
        min1=s.min((1,2)),min200=u.min((1,2)),speed=speed.mean(1))
    return residual.reshape(b,-1),stats
def plan(a):
    design=plans(a.seed,600)
    worlds={'stand_'+c['label']:c for c in env.draw(a.soil,4,20)}
    first=['0','4','8','stand_00_flat','stand_02_uphill','stand_03_round']
    second=first+['12','16','v12']+[k for k in worlds if '_01_'in k or k.endswith(('_left_up','_wheel_drag'))]
    if a.smoke:first=second=['0','4','8','stand_00_flat']
    second=list(dict.fromkeys(second))
    assert set(second)<=set(design)|set(worlds)
    return design,{k:v for k,v in worlds.items()if k in second},first,second
def show(v,i):
    keys=['cost','drift','peak','end','front_y','rise','leg','gyro','rms','min1','min200','speed']
    return [round(float(v[k][i]),4)for k in keys]
def run(a):
    tic=time.monotonic()
    torch.set_num_threads(1)
    checker()
    draw=read(INDEX);assert draw['keys']==list(KEYS)
    design,worlds,first,second=plan(a)
    ix,step,lo,hi=bounds()
    base=np.stack([np.asarray(draw['options'][k]['values'],'f')for k in (0,52,3)])
    begin=base[1].copy()
    rng=np.random.default_rng(a.seed)
    assert np.all(base[:,np.setdiff1d(np.arange(base.shape[1]),ix)]==base[0,np.setdiff1d(np.arange(base.shape[1]),ix)])
    dest=P/'staged29'/a.name;dest.mkdir(parents=True)
    save(dest/'plan.json',dict(settings=vars(a),source=digest(INDEX),engine=digest(NET/'model.so'),
        code=digest(Path(__file__)),reference=digest(P/"trialD28.py"),columns=ix.tolist(),first=first,second=second,worlds=worlds,design=design))
    if not 240<=a.screen<=580:raise ValueError('screen')
    with mp.get_context('fork').Pool(a.workers,initializer=prepare,initargs=(design,worlds))as pool:
        h0=records(pool,base,first,a.screen)
        check(h0,first)
        _,stats0=assess(h0)
        for j in range(3):print('base',j,show(stats0,j),round(time.monotonic()-tic,1))
        if a.smoke:return
        center=begin.copy()
        history=[]
        for it in range(a.rounds):
            # Recenter signed perturbations at the current controller, fit
            # an affine map to all measured residuals, then vary the step
            # length. Evaluate the nonlinear closed-loop costs of each proposal.
            radius=.73*(.83**it)
            if it%2==0:
                D=np.eye(len(ix))
                if it==0:D=D[np.r_[np.arange(12),np.arange(24,len(ix))]]
            else:
                D=np.linalg.qr(rng.normal(size=(len(ix),len(ix))))[0]
            probes=np.vstack([D,-D])*radius
            banking=np.repeat(center[None],len(probes),axis=0)
            banking[:,ix]=np.clip(center[ix]+step*probes,lo,hi)
            X=(banking[:,ix]-center[ix])/step
            h=records(pool,np.vstack([center,banking]),first,a.screen)
            residual,m=assess(np.vstack([h0,h]))
            hess=np.linalg.lstsq(X,residual[4:]-residual[3],rcond=.0001)[0]
            targets=[]
            for choice in [0,.15,.34,1.]:
                active=np.ones_like(step)
                # Control how much the forward predictor may influence
                # the opening stance in straight-line motion.
                active[-10:]=choice
                q=hess*active[:,None]
                A=q@q.T
                B=-(q@residual[3])
                for reg in [.07,.7,4.8]:
                    grad=active*np.linalg.solve(A+np.eye(len(step))*reg,B)
                    grad=grad/max(1.,np.linalg.norm(grad)/(3.8*radius))
                    for weight in [.55,1.19]:
                        row=center.copy()
                        row[ix]=np.clip(begin[ix]+step*np.clip(
                            (center[ix]-begin[ix])/step+grad*weight,-3.15,3.15),lo,hi)
                        targets.append(row)
            extra=records(pool,targets,first,a.screen)
            H=np.concatenate([h0,h,extra])
            allbank=np.vstack([base,center,banking,targets])
            _,table=assess(H)
            victory=np.argsort(table['cost'][3:])+3
            pick=int(victory[0])
            center=allbank[pick].copy()
            print('epoch',it,'pick',pick,show(table,pick),round(time.monotonic()-tic,1))
            top=np.unique(np.r_[victory[:3],np.argmin(np.where(
                  table['front_y']<=table['front_y'][1]+.015,table['cost'],1.e8)),np.argmin(table['maxdrift'])])
            for i in top:
                if any(np.array_equal(allbank[i],r[0])for r in history):continue
                history.append((allbank[i],it,int(i),float(table['cost'][i])))
            np.savez_compressed(dest/('step%d.npz'%it),features=residual,values=allbank,**table)
        chosen=sorted(history,key=lambda x:x[-1])[:a.final]
        finalists=np.vstack([base,*[r[0]for r in chosen]])
        hf=records(pool,finalists,second,600)
    check(hf,second)
    _,table=assess(hf)
    np.savez_compressed(dest/'full.npz',h=hf.astype('f'),values=finalists,**table)
    rows=[]
    for i,q in enumerate(finalists):
        assert np.all(q[np.setdiff1d(np.arange(len(q)),ix)]==base[0][np.setdiff1d(np.arange(len(q)),ix)])
        origin=dict(parent=[0,52,3][i])if i<3 else dict(epoch=chosen[i-3][1],index=chosen[i-3][2])
        rows.append(dict(axis=0,values=q.tolist(),meta=dict(name=a.name+':'+str(i),source=origin,
             results={k:float(t[i])for k,t in table.items()})))
        print(i,show(table,i))
    out=dest.parent/(a.name+'.json')
    save(out,dict(keys=list(KEYS),options=rows,source=digest(dest/'plan.json'),raw=digest(dest/'full.npz')))
    print('saved',len(rows),digest(out),round(time.monotonic()-tic,1))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--smoke',action='store_true')
    for k,v in dict(workers=5,rounds=5,seed=9411181,soil=1837721,screen=289,final=16).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
