"""Mixed-domain yaw training with proportional startup and steady-state updates.

The two suites use independent start states. Full SDK packets include
the warm-up, sensor bias and scheduling. The second suite uses a physically
settled stance with a random incline, tyre collision shape and rolling drag.
The same policy receives the same 57 channels in both suites. All objective
signals that require simulator access are computed after a rollout.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time
import numpy as np
from . import rollD35 as rig
from .rollD35 import read,save,P,KEYS,CONFIG,digest
from .nativeD38 import Domain,Starts,draw,observe_noise,COMMANDS
from .entryD48 import geometry
def init(sdks,terrain):
    global cases,registry
    rig.start(sdks)
    cases=terrain;registry={}
def terrain(i):
    case=cases[i]
    domain=Domain(**case['domain'])
    sim=Starts([domain],settle=case['settle']).batch([0],1)
    noise=observe_noise(1000,1.,case['seed'])*np.float32(domain.sensor)
    z=domain.floor_orientation()[1]if domain.incline_x_deg or domain.incline_y_deg else None
    return sim,noise,z
def simulate(task):
    i,j,kind,k,n,row=task
    if kind=='sdk':
        if k not in rig.cache:rig.cache[k]=rig.Plant(rig.conditions[k])
        h=rig.cache[k].run(row,2,n)[:,:28]
    else:
        if k not in registry:registry[k]=terrain(k)
        sim,noise,z=registry[k]
        sim.reset();sim.obs[0,6:9]=COMMANDS['yaw']
        h=np.empty((n,28),'f')
        for t in range(n):
            u=rig.link.engine.run(None,dict(par=row[None],obs=sim.obs+noise[t]))[0]
            rec=sim.step(u)[0]
            if rec[46]:raise RuntimeError('physics warning')
            h[t]=rec[:28]
            if z is not None:h[t,3]=z@sim.ds[0].qpos[:3]
    return i,j,h
def batch(pool,x,labels):
    result=[np.empty((len(x),n,28),'f')for _,_,n in labels]
    jobs=[(i,j,*what,row)for j,what in enumerate(labels)for i,row in enumerate(x)]
    for i,j,h in pool.imap_unordered(simulate,jobs):result[j][i]=h
    assert all(np.isfinite(h).all()for h in result)
    return result
def refs(history,labels,terrain):
    # Reference trajectories are from two development runs. Only the
    # unchanged controller is used for matching here.
    path=P/'staged48/d48a'
    src=read(path/'plan.json')['final']
    with np.load(path/'final.npz')as f:sdk=f['h'][1]
    for h,(group,index,n) in zip(history,labels):
        if group=='sdk':
            exp=sdk[src.index(index),:n,:28]
        else:
            name=terrain[index]['label']+'-yaw.npz'
            with np.load(P/'staged40/d40a/traces'/name)as f:exp=f['h'][6,:n,:28]
        np.testing.assert_array_equal(h[1],exp,err_msg=str((group,index)))
def measure(h):
    h=h.astype('d');w=h[:,:,2]*1000.
    n=w.shape[1];c=np.concatenate([np.zeros((len(h),1)),w.cumsum(1)],1)
    yaw=np.cumsum(w*.00002,1)
    z=np.cumsum((h[:,:,0]+h[:,:,1]*1j)*20.*np.exp((yaw-w*.00001)*1j),axis=1)
    mov=lambda k:(c[:,k:]-c[:,:-k])/k
    rms=lambda x:np.sqrt(np.maximum(0.,np.mean(x*x,1)))
    tail=slice((90 if n>165 else 12),None)
    l=np.sqrt(np.maximum(0.,h[:,:,12:28].mean(1)))
    return dict(s=w,u=mov(10),f=mov(50),speed=w.mean(1),drift=abs(z).max(1),
        sd=w[:,tail].std(1),gyro=1000.*rms(np.hypot(h[:,tail,6],h[:,tail,7])),
        leg=1000.*rms(h[:,tail,9]),fr=l[:,7],hr=l[:,12],rms=rms(l),peak=h[:,:,10].max(1))
def assess(data):
    terms=[];scores=[];pos=lambda x:np.maximum(0.,x)
    for h in data:
        a=measure(h);w=a['s'];n=len(w);uf=a['u'];f=a['f']
        weak=uf.min(1);one=f.min(1)
        bump=lambda k,eps=0.:pos(a[k]-a[k][1]-eps)
        loss=3.4*pos(9.-weak)+11.*pos(1.4-weak)+pos(28.-one)*1.74
        speed=abs(a['speed']-50.)
        motion=1.7*speed+.76*a['drift']+1.6*bump('drift',1.)+3.*pos(speed-speed[1]-.5)
        gait=.93*a['sd']+.53*a['leg']+.94*a['gyro']+1.7*bump('sd',.8)+1.43*bump('leg',1.)
        effort=420.*a['fr']+510.*bump('fr',.0008)+27.*a['hr']+104.*a['rms']+1.37*a['peak']
        scores.append(np.stack([loss,motion,gait,effort,weak,one,a['sd'],a['drift'],a['fr'],a['hr']],1))
        # Retain adjacent windows so changes in the time of the minimum are tracked.
        terms.append([pos(8.5-uf)*1.57, pos(30.-f)*.23, (uf-50.)/np.sqrt(uf.shape[1])/3.,
            (w-50.)/np.sqrt(w.shape[1])/5.3, np.stack([speed*.82,a['drift']*.42,bump('drift')*.62],1),
            np.stack([a['gyro']*.24,a['leg']*.175,a['sd']*.32],1),
            np.stack([(a['fr']-a['fr'][1]+.004)*527.,(a['hr']-a['hr'][1]+.06)*19.,
                (a['rms']-a['rms'][1]+.009)*128.],1)])
    r=np.stack(scores,axis=1)
    c=r[:,:,:4];c=c-c[1:2]
    agg=.74*c.mean(1)+.26*c.max(1)
    worst=r[:,:,4].min(1)
    bad=(r[:,:,4]<=0.).sum(1)
    agg[:,0]+=33.*bad+11.*pos(4.-worst)+34.*pos(-worst)
    table=np.stack([bad,worst,r[:,:,5].min(1),*np.moveaxis(r[:,:,6:].mean(1),-1,0),agg.sum(1)],1)
    return agg,table,[np.concatenate(q,1)for q in zip(*terms)]
def bounds():
    names,_,steps,_=geometry()
    d=dict(zip(names,steps))
    d.update(shock_history=.055,shock_cross=.089,shock_minimum=.088,shock_floor=.008,
      shock_start=.037,shock_rise=.021,shock_end=.044,shock_fall=.032,shock_entry_steer=.31,
      shock_yaw_d=.021,shock_yaw_w=.63,shock_yaw_feedback=.095,shock_yaw_servo=.093,
      shock_drive_slew=.027,shock_acquire_rate=.18,shock_spin_support=.0029,
      cyclic_yaw_d=.0063,cyclic_yaw_w=.17,cyclic_yaw_feedback=.018,cyclic_yaw_servo=.046,
      cyclic_wheel_mix=.082,cyclic_floor=.004,cyclic_minimum=.041,cyclic_axis=.089,
      yaw_w=.013,w_gain=.009,w_wheel=.009,spin_trim=.00012,turn_sway=.00017)
    lo,hi=np.array([CONFIG[k][:2]for k in d]).T
    lo=np.where(lo.astype('f').astype('d')<lo,np.nextafter(lo.astype('f'),np.float32(np.inf)),lo)
    hi=np.where(hi.astype('f').astype('d')>hi,np.nextafter(hi.astype('f'),np.float32(-np.inf)),hi)
    return np.array([KEYS.index(k)for k in d]),np.array(list(d.values())),lo,hi
def improve(features):
    blocks=[]
    for x in features:
        n=(len(x)-1)//2
        J=(x[1:n+1]-x[n+1:])*.5
        bend=(x[1:n+1]+x[n+1:])*.5-x[:1]
        blocks.append((J@J.T,J@x[0],(bend*bend).sum(1)))
    for w in [[1.,1.,.23,.08,.26,.33,.37],[.23,.3,.72,.17,.23,.61,1.5],
              [.17,.21,.18,.15,.33,1.81,.42],[1.3,.12,.04,.01,.04,.02,.07]]:
        for damp in [.13,1.34]:
            H=np.eye(n)*3.*damp;g=np.zeros(n)
            for k,(m,b,q) in zip(w,blocks):
                H+=k*(m+damp*np.diag(q));g+=k*b
            v=np.linalg.solve(H,-g)
            v/=max(1.,np.linalg.norm(v)/2.55)
            for radius in (.34,.86,1.44):yield radius*v
def run(a):
    tic=time.monotonic()
    source=P/'staged48/d48a.json'
    poses=read(source);assert poses['keys']==list(KEYS)
    rows=[0,1,3,16,17,20]
    baseline=np.asarray([poses['options'][k]['values']for k in rows],'f')
    rng=np.random.default_rng(a.seed)
    sdk=rig.settings(5190736,draws=28);rock=draw(2135687,24,20)[:64]
    idx,scale,lo,hi=bounds();n=len(idx)
    early=[('sdk',i,76)for i in [20,36,5]]+[('rough',i,76)for i in [6,38,40,41,43,46]]
    extra=[('sdk',15,235),('sdk',30,327),('sdk',42,278),('rough',47,171),('rough',7,162),('rough',39,366)]
    more=[('sdk',i,395)for i in [0,2,5,8,15,20,30,34,36,42]]+[('rough',i,486)for i in [0,1,6,7,38,39,40,41,42,43,44,46,47,55,63]]
    if a.smoke:early=[early[0],early[-1]];extra=[extra[0],extra[-3]];more=early+extra
    dest=P/('stage'+a.name[:3])/a.name;dest.mkdir(exist_ok=False,parents=True)
    save(dest/'plan.json',dict(settings=vars(a),source=digest(source),script=digest(Path(__file__)),
         controller=digest(Path('s10/control.py')),sdk=sdk,rough=rock,keys=[KEYS[i]for i in idx],scale=scale.tolist(),
         first=early,second=extra,third=more,rows=rows))
    weights=np.array([[1.0,1.,1.,1.],[2.,.38,.21,.25],[1.,1.02,1.6,1.42],[.42,.61,.57,3.81]])
    candidates={}
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(sdk,rock))as pool:
        refs0=batch(pool,baseline,early+extra)
        refs(refs0,early+extra,rock)
        _,stats,_=assess(refs0)
        print('control',stats.round(4).tolist(),round(time.monotonic()-tic,1),flush=True)
        if a.smoke:return
        center=baseline[1].copy()
        for epoch in range(a.gens):
            focus=(epoch%5==0)
            cfg=early if focus else early+extra
            base=refs0[:len(cfg)]
            radius=[.49,.60,.34,.82,.29,.4][epoch%6]
            width=a.pairs
            D=np.linalg.qr(rng.normal(size=(n,width)))[0].T
            if focus:D[:,-12:]=0.
            D*=radius*2.5
            def row(delta):
                z=center.copy()
                z[idx]=np.clip(center[idx].astype('d')+delta*scale,lo,hi)
                return z
            group=np.stack([center,*[row(q)for q in D],*[row(-q)for q in D]])
            first=batch(pool,group,cfg)
            _,_,features=assess(first)
            trial=np.stack([row(v@D)for v in improve(features)])
            second=batch(pool,trial,cfg)
            cost,stats,_=assess([np.concatenate(r)for r in zip(base,first,second)])
            bank=np.vstack([baseline,group,trial])
            chosen=int(np.argmin((cost@weights[epoch%len(weights)])[len(baseline):]))+len(baseline)
            center=bank[chosen].copy()
            np.savez_compressed(dest/f'epoch-{epoch}.npz',values=bank,cost=cost,stats=stats)
            print('epoch',epoch,'row',chosen,'stats',*stats[chosen].round(5),round(time.monotonic()-tic,1),flush=True)
            if not focus:
                for k in np.argsort(cost@weights.T,0)[:6].ravel():
                    x=bank[k]
                    if (x==baseline).all(1).any():continue
                    candidates.setdefault(x.tobytes(),(x,cost[k],[epoch,int(k)]))
        people=list(candidates.values())
        ranked=np.argsort(np.stack([p[1]for p in people])@weights.T,0)
        selected=list(dict.fromkeys(ranked.ravel().tolist()))[:a.final]
        bank=np.vstack([baseline,*[people[i][0]for i in selected]])
        test=batch(pool,bank,more)
    refs(test,more,rock)
    cost,stats,_=assess(test)
    np.savez_compressed(dest/'mixed.npz',values=bank,cost=cost,stats=stats,**{'h'+str(j):v for j,v in enumerate(test)})
    opts=[]
    for i,x in enumerate(bank):
        origin=['d48a',rows[i]]if i<len(rows)else people[selected[i-len(rows)]][2]
        opts.append(dict(axis=2,values=x.tolist(),meta=dict(name=a.name+':'+str(i),source=origin)))
        print(i,*stats[i].round(5),origin)
    target=dest.parent/(a.name+'.json')
    save(target,dict(options=opts,keys=list(KEYS),plan=digest(dest/'plan.json'),trace=digest(dest/'mixed.npz')))
    print('stored',len(opts),digest(target),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--smoke',action='store_true')
    for k,n in dict(workers=6,pairs=19,gens=6,final=16,seed=638281).items():p.add_argument('--'+k,type=int,default=n)
    run(p.parse_args())
