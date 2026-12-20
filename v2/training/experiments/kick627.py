"""Fit a lower peak during the first half stride at one-row precision.

Retain signed transverse travel and the associated displacement. Include
the perturbed motor response after the correction fades away.
"""
import argparse,copy,time
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from .single606 import graph,session as normal
from .native613 import Engine
from .scalar610 import C
from .eval414 import matrix
from .lateral411 import P,read
def session(blob):
    if isinstance(blob,bytes):return normal(blob)
    return Engine(blob)

from . import lateral411 as lat
from .learn499 import Pool,sha,KEYS,save,root,good
from .learn536 import suggest

def make_start(label,k,n,params,engine,stock):
    init,seed=lat.context(label)
    if init.domains[0].sensor!=0.:raise ValueError('use nominal starts')
    sim=init.batch([0],1);sim.obs[:,7]=.05
    records=[]
    for i in range(n):
        if i==k:
            mid=copy.copy(init)
            mid.starts=[copy.copy(sim.ds[0])]
            mid.obs=sim.obs.copy()
            test=mid.batch([0],1)
        cmd=stock.run(None,{'obs':sim.obs})[0]
        deployed=engine.run(None,{'obs':sim.obs,'par':params[None]})[0]
        np.testing.assert_array_equal(cmd,deployed,err_msg=f'{label} step {i}')
        result=sim.step(cmd).copy()
        if i>=k:
            np.testing.assert_array_equal(test.step(cmd),result)
            np.testing.assert_array_equal(test.obs,sim.obs)
        records.append(result[0])
    return mid,np.stack(records)

def init_worker(blob,start,skip):
    global actor,worlds,cut
    torch.set_num_threads(1)
    actor=session(blob);worlds=start;cut=skip

def rollout(task):
    index,label,p=task
    start,ref=worlds[label]
    h=ref.copy()
    sim=start.batch([0],1)
    feed={'obs':sim.obs,'par':p[None]}
    for i in range(cut,len(h)):
        h[i]=sim.step(actor.run(None,feed)[0])[0]
    if not np.isfinite(h).all() or h[:,46].any():raise ValueError((index,label))
    if index==0:np.testing.assert_array_equal(h,ref)
    return index,label,h[:,:28]

def losses(history,cut,focus):
    h=history.astype(float)
    if cut!=0:raise ValueError('full start required')
    x,y,w=[h[:,:,j] for j in range(3)]
    angle=w.cumsum(0)*.02
    pos=(x*np.cos(angle-.01*w)-y*np.sin(angle-.01*w)).cumsum(0)*.02
    gy=np.hypot(h[:,:,6],h[:,:,7]);dv=h[:,:,9]
    effort=np.sqrt(h[:,:,12:28].mean(0))
    def low(q):return good(q[0]-q)
    def high(q):return good(q-q[0])
    def change(q):return q-q[:,:1]
    def top(q):return abs(q).max(0)
    def avg(q,k):
        z=np.concatenate((np.zeros_like(q[:1]),q.cumsum(0)),0)
        return (z[k:]-z[:-k])/k
    def alter(q):return top(change(q[-8:]))
    t=np.arange(len(y))[:,None]+1.
    ref=.05*(1.-np.exp(-.41*t))
    fine=1./np.sqrt(32.);c=len(y)**-.5
    early=y[2:34];delta=np.diff(y,axis=0)
    short=avg(y,4);lag=avg(y,10)
    speed=early.max(0);floor=early.min(0)
    lo=lag.min(0);bottom=short.min(0)
    crest=y.max(0);yaw=top(angle)
    err=(y-.05).cumsum(0)*.02
    span=slice(32,None)
    emphasis=1.73 if focus=='smooth' else 1.18
    track=np.vstack((fine*(early-.05)/.00152,fine*delta[:32]/.00334,
        fine*good(early-.065)/.00076,fine*good(.033-early)/.00078,
        good(speed-.063)/.0018,c*err/.00147,good(.021-floor)/.00218,
        c*(y-ref)/.00236,c*good(.029-short)/.00101,c*good(short-.065)/.00138,
        c*good(.031-lag)/.00147,low(lo)/.00206,high(crest)/.0044,err[49]/.00126,
        good(.003-y[0])/.00201,good(.013-y[1])/.0021,change(y[-8:])/.0213))
    course=np.vstack((c*w/.012,c*angle/.00227,c*x/.0064,c*pos/.0023,
        high(yaw)/.0018,good(yaw-.0113)/.0026,high(top(pos))/.00084,
        change(angle[-5:])/.0075,change(pos[-5:])/.0038))
    ride=np.vstack((c*gy/.042,c*dv/.075,c*delta/.005,high(root(gy))/.0032,
        high(root(dv))/.0021,c*good(gy-.139)/.014,c*good(dv-.203)/.032,
        change(dv[-5:])/.13))
    force=np.vstack((high(effort).T/.035,high(effort[:,7])/.00078,
        high(effort[:,6])/.0105,high(effort[:,5])/.009,effort[:,7]/.004))
    priority=speed*13187+good(speed-.068)*9189+short[:32].max(0)*7493
    priority+=root(early-.05)*19814+root(delta[:31])*6187+good(.026-floor)*11588
    priority+=crest*4359+root(y-.05)*7373+top(err)*15417+abs(err[49])*14712
    priority+=low(bottom)*7291+low(lo)*14576+good(.016-y[1:]).sum(0)*8794
    priority+=good(.006-y[0])*14582+good(.024-lo)*10942+good(.027-lo)*4293
    stability=yaw*17421+top(pos)*12538+root(w)*2561+root(x)*3662
    stability+=high(yaw)*11161+high(top(pos))*7633+high(top(w))*1492
    reduce=high(root(gy))*8761+high(root(dv))*14283+root(gy)*2801+root(dv)*1957
    reduce+=high(effort[:,7])*45512+high(effort[:,6])*2109+high(effort[:,5])*1862
    preserve=alter(angle)*3798+alter(y)*1351+alter(pos)*9883+alter(w)*484
    total=priority*emphasis+stability+reduce+preserve
    metrics=np.vstack((yaw,speed,top(err),top(pos),root(w),floor,crest,bottom,lo,root(gy),root(dv),
        effort[:,5],effort[:,6],effort[:,7],root(y-.05),root(x))).T
    return [track*emphasis,course,ride,force],total,metrics

def profile(a):
    p={}
    def spline(prefix,fields,low,high):
        for k,v in fields.items():
            for i in range(low,high):
                p[f'{prefix}_{k}_{i:02d}']=v
    spline('begin',dict(slide=.0042,heading=.0025,lean=.0022,load=.0025,press=.0023,
        front=.0024,roll=.036,steer=.041),0,8)
    if a.mode in ('full','load'):
        spline('press',dict(abduct=.0025,thigh=.0025,bend=.0023,rim=.036),0,8)
    if a.mode=='full':
        spline('begin',dict(slide=.0036,heading=.0021,press=.0024,roll=.027),8,14)
    return p

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage627')/a.name
    dest.mkdir(exist_ok=False,parents=True)
    pool=Pool(a.source);base=pool.base;parent=base.copy()
    table=profile(a);indices=np.array([KEYS.index(k)for k in table])
    ranges=np.array(list(table.values()))
    steps=round(50.*max(base[KEYS.index('entry')],base[KEYS.index('rise')]))
    if steps!=130 or a.cut!=0 or a.ticks<52:raise ValueError('incorrect support')
    d=a.dims;first=2+2*d;n=first+15
    spec=dict(source=str(a.source),sha=sha(a.source),script=sha(Path(__file__)),
              control=sha(Path('s10/control.py')),tag=str(a.policy),policy_sha=sha(a.policy),
              slots=a.scenes,seed=a.seed,gens=a.gens,ticks=a.ticks,cut=a.cut,
              columns=table,dims=d,radius=a.radius,native=a.native,mode=a.mode,verified=a.verified,offset=a.offset,focus=a.focus)
    save(dest/'plan.json',spec)
    net=graph() if a.native=='ort'else C/a.native
    if a.native!='ort':
        import json
        verify=read(net/(a.verified+'.json'))
        assert verify['compiled']==sha(net/'model.so') and verify['runner']==sha(Path('build/native613.so'))
        assert verify['inputs']==sha(net/'spec.json') and sum(t[2]for t in verify['tests'])>=9000
    one=session(net);stock=lat.b.policy_session(a.policy)
    starts={s:make_start(s,a.cut,a.ticks,base,one,stock)for s in a.scenes}
    if a.offset:
        if a.cut:raise ValueError('warm offset requires cold start')
        k,i=a.offset.split(':')
        path=P/('stage'+k[:3])/(k+'.json')
        parent=matrix(read(path))[int(i)].copy()
        pool.add(parent,offset=a.offset,sha=sha(path))
    print(a.name,n,'starts verified',a.scenes,'sec',round(time.monotonic()-tic,1),flush=True)
    keep=np.array([0,1,2,5,6,7,8,12,14,19,24,31])
    moves=np.zeros((15,len(table)))
    moves[:]=rng.standard_normal(moves.shape)*.0065
    with mp.get_context('fork').Pool(a.workers,initializer=init_worker,initargs=(net,starts,a.cut))as jobs:
        for g in range(a.gens):
            amp=a.radius*(1.-.61*g/a.gens)*[.81,1.17,.42,.29,.63][g%5]
            weight=np.array([1.7 if any(j in k for j in ('slide','lean','roll'))else 1.27 if 'heading'in k else .88 for k in table])
            subset=rng.choice(len(indices),d,replace=False,p=weight/weight.sum())
            rows=np.repeat(parent[None],n,axis=0)
            rows[0]=base
            delta=np.zeros((n,len(table)))
            delta[2:2+d,subset]=np.eye(d)*amp
            delta[2+d:first]=-delta[2:2+d]
            delta[first:]=moves
            rows[2:,indices]=np.clip(parent[indices].astype('d')+ranges*delta[2:],
                                        pool.lo[indices],pool.hi[indices])
            stats={s:np.empty((a.ticks,n,28),'f')for s in a.scenes}
            tasks=[(i,s,params)for i,params in enumerate(rows)for s in a.scenes]
            for i,k,h in jobs.imap_unordered(rollout,tasks):stats[k][:,i]=h
            blocks=[];values=[];summary=[]
            for key in a.scenes:
                r,c,m=losses(stats[key],a.cut,a.focus)
                blocks.append(r);values.append(c-c[0]);summary.append(m)
            val=np.stack(values);metric=np.stack(summary)
            cost=val.mean(0)+.31*val.max(0)+.25*val[0]+good(metric[:,:,1].max(0)-.083)*9890
            cost+=.12*np.sort(val,axis=0)[-min(2,len(val)):].mean(0)
            if a.focus=='direction':cost+=metric[:,:,1].max(0)*41933+metric[:, :, 1].mean(0)*37512
            cost+=np.sum(((rows[:,indices]-base[indices])/ranges)**2,1)*2.57
            if not np.isfinite(cost).all():raise ValueError('bad proposal')
            j=int(np.argmin(cost))
            # A rejected center can fall back to row zero.
            blocks=[np.vstack(b)/np.sqrt(len(b)) for b in zip(*blocks)]
            med=(parent[indices]-base[indices])/ranges
            candidates=suggest(blocks,amp,d,med[subset],np.ones(d),np.zeros(d))
            step=np.zeros((len(keep),len(table)))
            if g%2:selection=keep
            else:selection=[2,3,4,9,10,11,13,15,17,22,27,30]
            level=np.array([.41,.29,.18,.65,.71,.24,.16,.39,.15,.49,.25,.37])
            step[:,subset]=candidates[selection]*level[:,None]
            shift=(parent[indices]-rows[j,indices])/ranges
            moves[:12]=step+shift
            moves[-3]=-.68*shift
            moves[-2]=.31*shift
            if j==1:
                topn=2+np.argsort(cost[2:first])[:3]
                moves[-3]=delta[topn].sum(0)*.49
                moves[-2]=delta[topn[1]]*.33
            next_step=2+np.argmin(cost[2:first])
            moves[-1]=delta[next_step]*.69
            parent=rows[j].copy()
            for k in dict.fromkeys([*np.argsort(cost)[:5],np.argmin(metric[:,:,1].max(0)),np.argmin(metric[0,:,1])]):
                pool.add(rows[k],round=g,row=int(k))
            np.savez_compressed(dest/f'round-{g:03d}.npz',cost=cost,scores=val,metrics=metric,
                 values=rows[:,indices],subset=subset,winner=j)
            print(g,j,round(cost[j]-cost[0],2),'yaw',np.rad2deg(metric[:,j,0]).round(3).tolist(),
                'peak',metric[:,j,1].round(5).tolist(),'min200',metric[:,j,8].round(5).tolist(),
                'sec',round(time.monotonic()-tic,1),flush=True)
    pool.store(dest.parent/(a.name+'.json'),plan=spec)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='ort')
    p.add_argument('--verified')
    p.add_argument('--mode',default='entry',choices=['entry','load','full'])
    p.add_argument('--focus',default='smooth',choices=['regular','smooth'])
    p.add_argument('--offset')
    p.add_argument('--source',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',default=['flat','seat0','seat4','seat8'])
    p.add_argument('--workers',type=int,default=5);p.add_argument('--ticks',type=int,default=161)
    p.add_argument('--gens',type=int,default=27);p.add_argument('--seed',type=int,default=6997712)
    p.add_argument('--cut',type=int,default=0);p.add_argument('--dims',type=int,default=21)
    p.add_argument('--radius',type=float,default=.091)
    main(p.parse_args())
