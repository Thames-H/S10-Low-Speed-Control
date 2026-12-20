"""Develop a steadier lateral gait from full-rate velocity residuals.

Use all three fixed SDK delays, with additional perturbed training histories.
In every rollout, disregard the first 136 frames for periodic measurements.
Monitor startup and the slowest ten-frame interval separately.
"""
import argparse,time,multiprocessing as mp
from pathlib import Path
import numpy as np
from . import rollD35 as rig
from .fitD36 import evaluate,batch
from .rollD35 import read,P,digest,save,KEYS,CONFIG
from .harmonicE08 import geometry,signals,betas

def extra_signals(t,h):
    # Endpoints of a whole number of strides are less sensitive to entry
    # time. Use a linear fit to the averaged course for the mean heading.
    w=t['w'][:,:,136:]
    t['vf']=w.std(-1)
    t['fastest']=w.max(-1)
    t['slowest']=w.min(-1)
    t['c10']=t['ten'].min(-1)
    t['cnom']=t['ten'][:,:3,90:].min(-1)
    t['z']=h[:,:,136:,3].astype(float).std(-1)*1e3
    t['speed']=w.mean(-1)
    t['heel']=np.sqrt(np.mean(h[:,:,135:,12:28].astype(float),axis=2))
    n=w.shape[-1]
    k=round(50./1.355)
    # Centred, over one whole gait period. Exclude settling.
    for key in ('path','degrees'):
        x=t[key][:,:,136:]
        c=np.add.accumulate(x,axis=2)
        p=(c[:,:,k:]-c[:,:,:-k])/k
        clock=np.arange(n-k)*.02
        d=clock-clock.mean()
        slope=p@(d/(d@d))
        t[key+'_rate']=slope
        t[key+'_mean']=p.mean(-1)
    return t

def loss(t):
    # Rows 0...3 are the same controls as in the comparison of E08.
    pos=lambda x:np.maximum(x,0.)
    def mean(x):return .66*x.mean(1)+.34*x.max(1)
    def delta(k):return t[k][:,:3]-t[k][2:3,:3]
    flat=t['vf'][:,:3]
    course=mean(32.*abs(delta('path_mean'))+76.*abs(delta('path_rate'))+
                137.*abs(delta('degrees_mean'))+721.*abs(delta('degrees_rate'))+
                112.*pos(abs(t['speed'][:,:3]-50.)-.13)+33.*pos(delta('drift')-.28))
    speed=mean(195.*delta('vf')+89.*pos(delta('vf')+.15)+11.*delta('fastest')-6.*delta('slowest')+
               34.*delta('angular')+12.*delta('heading')+23.*delta('surge')+
               25.*delta('cruise')+210.*delta('z')+26.*pos(-delta('cnom')-.3))
    load=delta('heel')
    extra=pos(load-np.tile([.008,.016,.013,.00024],4))
    heat=mean(720.*delta('hr')+7900.*delta('fr')+840.*delta('net')+
             1140.*extra.sum(-1)+12100.*extra[:,:,3::4].sum(-1)+7070.*pos(delta('fr')))
    risk=mean(77.*pos(-delta('c10')-.55)+90.*pos(delta('drift')-.65)+115.*pos(delta('turn')-.12))
    if t['c10'].shape[1]>3:
        low=t['c10'][:,3:]
        risk+=mean(54.*pos(3.15-low)+180.*pos(1.7-low)+11.*pos(low[2:3]-low-1.))
        risk+=mean(47.*pos(t['vf'][:,3:]-t['vf'][2:3,3:]-.17))
    table=np.column_stack([course,speed,heat,risk])
    brief=np.column_stack([flat.mean(1),flat.max(1),t['speed'][:,:3].mean(1),t['cnom'].min(1),
         t['c10'].min(1),t['drift'][:,:3].max(1),t['angular'][:,:3].mean(1),
         t['heading'][:,:3].mean(1),t['z'][:,:3].mean(1),t['fr'][:,:3].max(1),
         t['hr'][:,:3].max(1),table.sum(1)])
    assert np.isfinite(brief).all()
    return table-table[2:3],brief

def improve(t,ref):
    n=t['w'].shape[0];blocks=[]
    def nom(k):return t[k][:,:3]
    def diff(k):return nom(k)-ref[k][2:3,:3]
    def size(x):return x/np.sqrt(x.size/n)
    def add(*args):
        d=np.concatenate([size(z).reshape(n,-1)for z in args],axis=1)
        jac=.5*(d[1::2]-d[2::2])
        curve=.5*(d[1::2]+d[2::2])-d[:1]
        blocks.append((jac@jac.T,jac@d[0],(curve*curve).sum(1)))
    rate=nom('w')[:,:,136:]
    rates=rate-rate.mean(-1,keepdims=True)
    add(rates/1.5,nom('harm')/1.5,(diff('vf')+1.52)/.27,
        (diff('slowest')-1.7)/1.3,(diff('fastest')+2.)/1.3)
    add((diff('angular')+1.2)/.57,(diff('heading')+1.3)/.89,
        (diff('z')+.051)/.033,(diff('cruise')+1.4)/1.,(diff('surge')+.84)/.64)
    add(diff('path_mean')/.21,diff('path_rate')/.066,
         diff('degrees_mean')/.032,diff('degrees_rate')/.0062,
         (nom('speed')-50.)/.16)
    add((diff('heel')+np.tile([.002,.001,.005,.00024],4))/np.tile([.018,.026,.025,.00071],4),
        (diff('fr')+.00091)/.00065,(diff('hr')+.019)/.014,
        (diff('net')+.0075)/.0057)
    add(np.maximum(-diff('c10'),0.)/.84,np.maximum(-diff('cnom')-.12,0.)/.35)
    for factors in [(2.3,1.7,1.15,1.3,2.),(1.,.77,4.6,.94,1.),(1.2,1.4,.62,6.,1.5),(3.4,1.2,.42,.42,.62)]:
        for damp in (.034,.38):
            width=len(blocks[0][1])
            H=np.eye(width)*.18*damp;b=np.zeros(width)
            for (M,v,q),c in zip(blocks,factors):
                H+=c*(M+damp*np.diag(q));b+=c*v
            v=np.linalg.solve(H,-b);v/=max(1.,np.linalg.norm(v)/4.5)
            for scale in [.45,1.,1.7]:yield scale*v

def run(a):
    tic=time.monotonic();folder=P/('stage'+a.name[:3]);root=folder/a.name
    root.mkdir(exist_ok=False,parents=True)
    path=P/'staged81/d81a.json';d=read(path);assert d['keys']==list(KEYS)
    ref=np.array([x['values']for x in d['options']],'f')
    control=ref[[0,1,12,2]]
    freq=float(control[2,KEYS.index('freq')])
    seed=ref[a.parent]
    assert a.ticks>230 and a.ticks<=600
    labels,ix,step,limits=geometry()
    cases=rig.settings(a.soil,draws=28)
    first=[0,1,2,19,36]
    later=[0,1,2,5,8,10,13,*range(15,43)]
    if a.smoke:first=[0,1,2];later=first;a.ticks=328;a.n=4;a.epochs=1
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
        h=rig.batch(pool,tab,1,first,a.ticks)
        return extra_signals(signals(h,freq),h)
    center=seed.copy()
    with mp.get_context('fork').Pool(a.workers,initializer=rig.start,initargs=(cases,))as pool:
        base=test(control)
        print('controls',np.round(loss(base)[1],3).tolist(),round(time.monotonic()-tic,1),flush=True)
        for epoch in range(a.epochs):
            r=[.52,.47,.66,.23,.29,.35][epoch%6]
            def row(delta):
                v=center.copy()
                v[ix]=np.clip(center[ix].astype('d')+delta*step*r,*limits)
                return v
            dim=len(ix)
            basis=np.asarray(list(betas(gen,epoch,dim)))
            if a.smoke:basis=basis[:8]
            probes=np.stack([center,*[row(e*sign)for e in basis for sign in (1.,-1.)]])
            a1=test(probes)
            updates=np.stack([row(v@basis)for v in improve(a1,base)])
            if a.smoke:updates=updates[1::3]
            a2=test(updates)
            whole={k:np.concatenate([base[k],a1[k],a2[k]],axis=0)for k in base}
            table=np.concatenate([control,probes,updates])
            cost,values=loss(whole)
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
    for k,n in dict(seed=134725,soil=5190736,epochs=6,n=16,ticks=524,workers=7,parent=12).items():
        p.add_argument('--'+k,type=int,default=n)
    run(p.parse_args())
