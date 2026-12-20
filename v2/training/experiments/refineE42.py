"""Tune positive yaw through paired packet interruptions, with perturbations at different phases.

Keep the mechanical draws and SDK initialization identical to the parent fit.
Rank on the weakest window and on the average tracking, joint and gait costs.
Every referenced pose and short trajectory is checked prior to optimization.
"""
import argparse,time,multiprocessing as mp
from pathlib import Path
import numpy as np
from . import rateE27 as fit
from .boundC66 import path,KEYS,sha,read
from .rollD35 import save

def run(a):
    tic=time.monotonic()
    src=path('e27a').with_suffix('')
    plan=read(src/'plan.json')
    ref=read(path('e27a'));assert ref['keys']==list(KEYS)
    folder=path(a.name).with_suffix('')
    folder.mkdir(parents=True)
    raw=np.array([r['values']for r in ref['options']],'f')
    start=[0,1,2,4,5,8,10]
    anchors=raw[start]
    ix,step,lo,hi=fit.bounds()
    unchanged=np.ones(len(KEYS),bool);unchanged[ix]=False
    assert (anchors[3:,unchanged]==anchors[2,unchanged]).all()
    keep=plan['third']
    high=[(20,268),(23,268),(18,660),(17,276),(6,328),(29,203),(1,473),(10,455)]
    if a.pilot:high=high[:3];a.limit=5
    first=[(keep[i][0],keep[i][1],n)for i,n in high]
    last=keep if not a.pilot else [keep[i]for i,n in high]
    save(folder/'plan.json',dict(settings=vars(a),source=sha(path('e27a')),prior=sha(src/'plan.json'),
        engine=sha(Path(fit.__file__)),controller=sha(Path('s10/control.py')),script=sha(Path(__file__)),
        plan=first,final=last,start=start))
    rng=np.random.default_rng(a.seed)
    def compose(i,j,t=0.,mix=None):
        row=raw[i].copy()
        d=raw[j,ix].astype('d')-row[ix].astype('d')
        alpha=t if mix is None else np.array([mix(k)for k in ix])
        row[ix]=np.clip(row[ix].astype('d')+alpha*d,lo,hi)
        return row
    probes=[];origins=[]
    for i,j in [(8,4),(8,5),(10,4),(8,6),(5,4),(4,8),(5,8)]:
        for t in ([.16,.35,.57,.81,1.16]if i!=4 and (i,j)!=(5,8)else [-.17,-.38,-.65]):
            probes.append(compose(i,j,t));origins.append([i,j,t])
    for i,j in [(8,4),(8,5),(10,4),(5,4)]:
        for prefix in ['rotor_wheel','rotor_twist','rotor_steer','rotor_extension','cyclic_']:
            for direction in (0,1):
                probes.append(compose(i,j,mix=lambda k:float(KEYS[k].startswith(prefix)==bool(direction))))
                origins.append([i,j,prefix,direction])
    for i in range(23):
        j0,j1=rng.choice([4,5,6,8,10],size=2,replace=False)
        t=rng.uniform(-.28,1.35,len(ix))
        probes.append(compose(j0,j1,mix=lambda k:t[np.argmax(ix==k)]))
        origins.append([int(j0),int(j1),i])
    if a.pilot:probes=probes[::13];origins=origins[::13]
    vals=np.vstack([anchors,*probes])
    with mp.get_context('fork').Pool(a.workers,initializer=fit.init,initargs=(plan['sdk'],plan['rough']))as pool:
        original=fit.batch(pool,vals[:len(anchors)],first)
        with np.load(src/'mixed.npz')as z:
            for (i,n),h in zip(high,original):np.testing.assert_array_equal(h,z['h'+str(i)][start,:n])
        print('verified',len(anchors),len(original),round(time.monotonic()-tic,1),flush=True)
        attempts=fit.batch(pool,np.stack(probes),first)
        cost,stats,_=fit.assess([np.vstack(q)for q in zip(original,attempts)])
        valid=(stats[:,0]==0)&(stats[:,1]>.25)
        score=cost.copy();score[:,0]+=260.*np.maximum(0.,1.45-stats[:,1])
        score[:,0]+=117.*np.maximum(0.,2.1-stats[:,1])
        weight=np.array([[1.,1.,1.,1.],[.71,.18,.31,3.6],[.62,2.8,1.,1.],[.43,.7,3.66,.86],[1.2,.23,1.,.26]])
        rank=score@weight.T
        rank+=15000.*(~valid)[:,None]
        uniq=set(x.tobytes()for x in anchors)
        picked=[]
        for u in np.argsort(rank[len(anchors):],axis=0).ravel():
            if probes[u].tobytes()in uniq:continue
            uniq.add(probes[u].tobytes())
            picked.append(int(u))
            if len(picked)>=a.limit:break
        print('screen',len(probes),np.count_nonzero(valid),stats[:,1].max(),len(picked),round(time.monotonic()-tic,1),flush=True)
        np.savez_compressed(folder/'early.npz',scores=score,stats=stats,values=vals)
        bank=np.vstack([anchors,*[probes[j]for j in picked]])
        rows=[['e27a',j]for j in start]+[origins[j]for j in picked]
        test=fit.batch(pool,bank,last)
    with np.load(src/'mixed.npz')as z:
        for t,r in zip(last,test):np.testing.assert_array_equal(r[:len(anchors)],z['h'+str(keep.index(t))][start])
    cost,stats,_=fit.assess(test)
    np.savez_compressed(folder/'mixed.npz',values=bank,cost=cost,stats=stats,**{'h'+str(k):r for k,r in enumerate(test)})
    options=[]
    for j,x in enumerate(bank):
        options.append(dict(axis=2,values=x.tolist(),meta=dict(name=a.name+':'+str(j),origin=rows[j])))
        print(j,*stats[j].round(5),rows[j])
    save(path(a.name),dict(keys=list(KEYS),options=options,plan=sha(folder/'plan.json'),trace=sha(folder/'mixed.npz')))
    print('done',len(options),sha(path(a.name)),round(time.monotonic()-tic,1))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--workers',type=int,default=7);p.add_argument('--limit',type=int,default=18)
    p.add_argument('--pilot',action='store_true');p.add_argument('--seed',type=int,default=825963)
    run(p.parse_args())
