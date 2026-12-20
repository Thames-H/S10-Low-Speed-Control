"""Improve yaw control through the support transfer after paired packet drops.

Alter only feedback gains used near active positive yaw. Include matched
rolling contacts, the previous held pose and normal-delay controls.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time
import numpy as np
from . import rollD35 as rig
from .rollD35 import read,save,P,KEYS,CONFIG,digest
from .nativeD38 import draw
from .mixedD64 import init,batch,refs as check_old
def refs(history,labels,terrain):
    with np.load(P/'stagee24/e24a/data.npz')as q:
        new=q['h'].reshape(-1,600,28)
        for u,label in zip(history,labels):
            kind,k,n=label
            if kind=='sdk'and k>=43:np.testing.assert_array_equal(u[2],new[k-43,:n],err_msg=str(label))
            else:check_old([u],[label],terrain)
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
        leg=1000.*rms(h[:,tail,9]),fr=l[:,7],fy=l[:,5],hr=l[:,12],rms=rms(l),peak=h[:,:,10].max(1))
def assess(data,paired=False):
    # Windows can fail early on slippery ground, or after several
    # revolutions of the contact cycle. Retain their actual timing.
    anchor=0 if paired else 2
    out=[];terms=[]
    pos=lambda x:np.maximum(x,0.)
    rel=lambda x:x-x[anchor:anchor+1]
    rms=lambda x:np.sqrt((x*x).mean(1))
    for h in data:
        u=measure(h);w=u['s'];v=u['u'];f=u['f'];n=len(w)
        one=f.min(1);weak=v.min(1)
        speed=abs(u['speed']-50.)
        d=lambda x:rel(u[x])
        flag=lambda x,margin:pos(d(x)-margin)
        close=pos(7.-v)
        slow=pos(31.-one)
        risk=35.*pos(8.1-weak)+47.*pos(3.9-weak)+4.*slow+16.*pos(-rel(weak)-1.6)
        # Penalize short reverse steps and carry-over jitter separately.
        kick=rms(pos(-w))
        variation=v.std(1)
        gait=9.*u['sd']+2.8*u['gyro']+4.2*u['leg']+19.*variation+23.*kick
        gait+=12.*flag('sd',.31)+11.*flag('gyro',.48)+7.7*flag('leg',.64)
        curve=abs((w[:,-65:].mean(1)-50.))
        motion=7.4*speed+2.1*curve+4.*u['drift']+15.5*flag('drift',.62)+4.5*pos(-rel(one)-1.4)
        effort=5340.*u['fr']+189.*u['hr']+348.*u['fy']+266.*u['rms']+2.*u['peak']
        effort+=6500.*flag('fr',.00047)+480.*flag('hr',.013)+437.*flag('fy',.003)
        out.append(np.stack([risk,motion,gait,effort,weak,one,u['sd'],u['drift'],u['fr'],u['hr']],1))
        terms.append([pos(8.6-v)*1.19,pos(30.-f)*.28,(v-50.)/np.sqrt(v.shape[1])/2.1,
            np.hstack([(w-50.)/np.sqrt(w.shape[1])/1.87,pos(2.-w)/7.]),
            np.stack([speed*.84,u['drift']*.34,flag('drift',0.)*.64],1),
            np.stack([(d('gyro')+2.7)*1.24,(d('leg')+2.5)*1.06,(d('sd')+1.35)*2.,
                      rel(variation)*1.26+1.7,rel(kick)*2.95+2.4],1),
            np.stack([(d('fr')+.0052)*1590.,(d('hr')+.061)*51.,(d('fy')+.008)*330.,
                      (d('rms')+.008)*223.],1)])
    r=np.stack(out,1);c=rel(r[:,:,:4])
    score=.65*c.mean(1)+.27*c.max(1)+.08*c[:,0]
    weak=r[:,:,4].min(1);bad=(r[:,:,4]<=0.).sum(1)
    score[:,0]+=135.*bad+46.*pos(4.9-weak)+157.*pos(1.25-weak)+132.*pos(-weak)
    score-=score[anchor:anchor+1]
    table=np.stack([bad,weak,r[:,:,5].min(1),*np.moveaxis(r[:,:,6:].mean(1),-1,0),score.sum(1)],1)
    return score,table,[np.concatenate(q,1)for q in zip(*terms)]
def bounds():
    d={}
    for field,t in zip(('wheel','twist','steer','extension'),(.095,.164,.11,.124)):
        for part in ('bias','gyro','forecast','mean','center','floor','high','lead',
                    'c','s','c2','s2','loss_c','loss_s','exchange','bank'):
            d['rotor_'+field+'_'+part]=t*(.28 if part=='bias'else 1.)
    d.update(cyclic_yaw_d=.009,cyclic_yaw_w=.186,cyclic_yaw_servo=.038,
        cyclic_yaw_feedback=.057,cyclic_axis=.124,cyclic_floor=.0051,cyclic_band=.004,
        cyclic_minimum=.029,cyclic_memory=.008,cyclic_drive_slew=.016,
        cyclic_spin_support=.005,cyclic_roll_d=.003,cyclic_rate=.0054,cyclic_wheel_mix=.10)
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
    source=P/'staged95/d95a.json'
    poses=read(source);assert poses['keys']==list(KEYS)
    rows=[0,1,4,3]
    baseline=np.asarray([poses['options'][k]['values']for k in rows],'f')
    rng=np.random.default_rng(a.seed)
    sdk=rig.settings(5190736,draws=28);rock=draw(2135687,24,20)[:64]
    idx,scale,lo,hi=bounds();n=len(idx)
    evalpack=P/'stagee24/e24a'
    study=read(evalpack/'plan.json')
    start=len(sdk)
    assert start==43
    from copy import deepcopy
    def add(k,mode,n,tire=1):
        plant=study['ids'].index(k)*2+tire
        pos=study['modes'].index(mode)
        idx=start+plant*len(study['modes'])+pos
        return ('sdk',idx,n)
    for item in study['plants']:
        for mode in study['modes']:
            q=deepcopy(item)
            q['index']=len(sdk);q['scenario']['timing']=mode
            sdk.append(q)
    early=[add(6,'lost_pair',244),add(66,'lost_pair',244),
           add(6,'both',244),add(38,'jitter',388),
           ('sdk',2,337),('sdk',42,368),('rough',44,905)]
    extra=[add(94,'stale',554),add(54,'lost_pair',492),add(46,'lost_pair',247),
           add(6,'lost_pair',267,0),('sdk',0,395),('sdk',26,392)]
    more=[('sdk',i,600)for i in [0,1,2,5,15,20,26,30,42]]+[
           ('rough',i,1000)for i in [0,1,21,40,41,42,43,44,47,55]]+[
           add(i,m,600)for i in [6,66,38,54,94,46]for m in ['jitter','lost_pair','both']]+[
           add(i,'lost_pair',600,0) for i in (6,66,94)]
    if a.smoke:
        early=early[:2];extra=[('sdk',0,185)];more=early+extra
    dest=P/('stage'+a.name[:3])/a.name;dest.mkdir(exist_ok=False,parents=True)
    save(dest/'plan.json',dict(settings=vars(a),source=digest(source),script=digest(Path(__file__)),prior=digest(evalpack/'data.npz'),plan=digest(evalpack/'plan.json'),
         controller=digest(Path('s10/control.py')),sdk=sdk,rough=rock,keys=[KEYS[i]for i in idx],scale=scale.tolist(),
         first=early,second=extra,third=more,rows=rows))
    weights=np.array([[.37,1.,1.,1.],[.21,1.,.65,2.26],[.22,.8,2.4,1.2],[1.1,.63,.59,.66]])
    candidates={}
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(sdk,rock))as pool:
        refs0=batch(pool,baseline,early+extra)
        refs(refs0,early+extra,rock)
        _,stats,_=assess(refs0)
        print('control',stats.round(4).tolist(),round(time.monotonic()-tic,1),flush=True)
        if a.smoke:a.pairs=3;a.gens=1;a.final=3
        center=baseline[2].copy()
        for epoch in range(a.gens):
            focus=(epoch<2 and a.gens>2)
            cfg=early if focus else early+extra
            base=refs0[:len(cfg)]
            radius=[.279,.172,.142,.231,.103,.081][epoch%6]
            width=a.pairs
            D=np.linalg.qr(rng.normal(size=(n,width)))[0].T
            if epoch%3==0:
                D[:,48:]*=.26
            if epoch%3==1:
                D[:,:32]*=.25
            D*=radius*2.37
            def row(delta):
                z=center.copy()
                z[idx]=np.clip(center[idx].astype('d')+delta*scale,lo,hi)
                return z
            group=np.stack([center,*[row(q)for q in D],*[row(-q)for q in D]])
            first=batch(pool,group,cfg)
            _,_,features=assess(first,paired=True)
            trial=np.stack([row(v@D)for v in improve(features)])
            if a.smoke:trial=trial[1::7]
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
        origin=['d95a',rows[i]]if i<len(rows)else people[selected[i-len(rows)]][2]
        opts.append(dict(axis=2,values=x.tolist(),meta=dict(name=a.name+':'+str(i),source=origin)))
        print(i,*stats[i].round(5),origin)
    target=dest.parent/(a.name+'.json')
    save(target,dict(options=opts,keys=list(KEYS),plan=digest(dest/'plan.json'),trace=digest(dest/'mixed.npz')))
    print('stored',len(opts),digest(target),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--smoke',action='store_true')
    for k,n in dict(workers=6,pairs=19,gens=6,final=16,seed=7349512).items():p.add_argument('--'+k,type=int,default=n)
    run(p.parse_args())
