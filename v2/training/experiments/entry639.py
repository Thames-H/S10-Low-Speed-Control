"""Use signed velocity and displacement to retrain the 2.5 cm/s entry.

This is independent of the 5 cm/s calibration. A fixed 50 Hz action
history is retained while training from each measured initial stance.
"""
from pathlib import Path
import argparse,time,multiprocessing as mp
import numpy as np,torch
from . import lateral411 as lat
from .learn499 import good,root,sha,KEYS,save
from .fine638 import starting,verify,session,propose
from .kick627 import init_worker,rollout

def reference(label,n,par,net):
    init,_=lat.context(label)
    if init.domains[0].sensor!=0.:raise ValueError('expected a nominal start')
    init.obs[0,7]=.025
    s=init.batch([0],1)
    feed={'obs':s.obs,'par':par[None]}
    records=[]
    for i in range(n):
        records.append(s.step(net.run(None,feed)[0])[0].copy())
    return init,np.asarray(records)

def losses(history,cut,focus):
    h=history.astype(float)
    x,y,w=[h[:,:,j]for j in range(3)]
    angle=w.cumsum(0)*.02
    pos=(x*np.cos(angle-.01*w)-y*np.sin(angle-.01*w)).cumsum(0)*.02
    gy=np.hypot(h[:,:,6],h[:,:,7]);dv=h[:,:,9]
    effort=np.sqrt(h[:,:,12:28].mean(0))
    def hi(v):return good(v-v[0])
    def top(v):return abs(v).max(0)
    def avg(q,k):
        z=np.concatenate((np.zeros_like(q[:1]),q.cumsum(0)),0)
        return (z[k:]-z[:-k])/k
    t=np.arange(len(y))[:,None]+1.
    ref=.025*(1.-np.exp(-.46*t))
    err=.02*(y-ref).cumsum(0)
    delta=np.diff(y,axis=0)
    short=avg(y,4);lag=avg(y,10)
    lo=lag.min(0);bottom=short.min(0)
    crest=y.max(0);yaw=top(angle)
    floor=y[1:].min(0)
    c=len(y)**-.5
    if focus=='late':
        weight=.24+.76*np.clip((t-32.)/39.,0.,1.)
    else:weight=1.
    track=np.vstack((c*(y-ref)*weight/.00149,c*delta/.00386,
          c*good(y-.041)*weight/.00086,c*good(.013-y)*weight/.00066,
          c*err/.00286,err[-1]/.0041,err[49]/.0036,
          c*(lag-.025)/.00194,c*good(.013-lag)/.00057,
          c*good(short-.048)/.00074,good(crest-.058)/.0058,
          good(.007-floor)/.002,good(.0025-y[0])/.0014))
    course=np.vstack((c*w/.016,c*angle/.0044,c*x/.0073,c*pos/.0033,
        hi(yaw)/.0037,good(yaw-.0157)/.003,hi(top(pos))/.0018))
    motion=np.vstack((c*gy/.026,c*dv/.045,c*delta/.005,hi(root(gy))/.0041,
        hi(root(dv))/.0032,c*good(gy-.138)/.024,c*good(dv-.174)/.039))
    force=np.vstack((hi(effort).T/.058,hi(effort[:,7])/.00096,hi(effort[:,3])/.0061,
        hi(effort[:,6])/.018,hi(effort[:,5])/.015,effort[:,7]/.005))
    weight_y=y-ref
    priority=root(weight_y*weight)*56461+root(delta)*12963+root(lag-.025)*29872
    priority+=top(err)*8394+abs(err[-1])*10762+abs(err[49])*7856
    priority+=good(.008-floor)*23572+good(.014-lo)*21178+good(.008-y).mean(0)*213451
    priority+=good(.004-y[0])*13541+good(-y).sum(0)*3482+good(crest-.061)*13739
    stability=yaw*17421+top(pos)*12538+root(w)*3195+root(x)*3763
    stability+=hi(yaw)*12212+hi(top(pos))*7133+hi(top(w))*1491
    reduce=hi(root(gy))*9351+hi(root(dv))*14283+root(gy)*4331+root(dv)*2157
    reduce+=hi(effort[:,7])*62317+hi(effort[:,6])*2433+hi(effort[:,5])*1986
    total=priority*1.46+stability+reduce
    metrics=np.vstack((yaw,crest,top(err),top(pos),root(w),floor,err[-1],bottom,lo,root(gy),root(dv),
              effort[:,5],effort[:,6],effort[:,7],root(weight_y),root(x))).T
    return [track*1.28,course,motion,force],total,metrics

def profile(a):
    p={}
    def spline(prefix,fields,low,high):
        for k,v in fields.items():
            for i in range(low,high):
                p[f'{prefix}_{k}_{i:02d}']=v
    if a.mode in ('early','both','main'):
        high=15 if a.mode=='early' else 23
        spline('begin',dict(slide=.0041,heading=.00229,lean=.00336,load=.00318,press=.0025),0,high)
        spline('lat',dict(glide=.0031,spin=.0018,steer=.035),0,14 if a.mode=='early' else 20)
        if a.mode!='main':
            spline('press',dict(abduct=.00245,thigh=.00212,bend=.00219,rim=.031),0,14 if a.mode=='early' else 27)
            spline('begin',dict(front=.00294,roll=.038,steer=.043),0,high)
    if a.mode in ('late','both','main'):
        spline('exchange',dict(shift=.0038,twist=.0023,spread=.00229,diagonal=.0021,front=.0022,
                               roll=.0026,heave=.0025),0,24)
        if a.mode=='late':
            spline('begin',dict(heading=.002,slide=.0034,load=.0026,lean=.0033),10,23)
            spline('lat',dict(glide=.00281,spin=.002,steer=.027),8,20)
            spline('press',dict(abduct=.0025,thigh=.0021,bend=.002),13,27)
    if a.mode in ('main','both'):
        p.update(depart_early=.24,depart_middle=.26,depart_end=.18,
                    depart_lift=.0006,depart_arm=.087,depart_bound=.018,depart_damp=.073,
                    onset_center=.0023,onset_front=.003,onset_lag=.008,onset_lean=.009,
                    onset_twist=.00198,onset_level=.003,onset_shift=.004,onset_pitch=.0028)
    return p

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage639')/a.name
    dest.mkdir(exist_ok=False,parents=True)
    pool,base=starting(a);parent=base.copy()
    table=profile(a);indices=np.array([KEYS.index(k)for k in table])
    ranges=np.array(list(table.values()))
    if a.ticks<52:raise ValueError('incorrect support')
    d=a.dims;first=2+2*d;n=first+15
    spec=dict(args={k:str(v) if isinstance(v,Path)else v for k,v in vars(a).items()},
        control=sha(Path('s10/control.py')),script=sha(Path(__file__)),columns=table)
    save(dest/'plan.json',spec)
    net=verify(a);one=session(net)
    starts={s:reference(s,a.ticks,base,one)for s in a.scenes}
    a.cut=0
    print(a.name,n,'starts verified',a.scenes,'sec',round(time.monotonic()-tic,1),flush=True)
    keep=np.array([0,1,2,5,6,7,8,12,14,19,24,31])
    moves=np.zeros((15,len(table)))
    moves[:]=rng.standard_normal(moves.shape)*.0065
    with mp.get_context('fork').Pool(a.workers,initializer=init_worker,initargs=(net,starts,a.cut))as jobs:
        for g in range(a.gens):
            amp=a.radius*(1.-.64*g/a.gens)*[.81,1.17,.42,.29,.63][g%5]
            weight=np.array([2.84 if any(j in k for j in ('slide','glide','shift'))else 1.54 if 'heading'in k else 1.21 if 'lean'in k else .83 for k in table])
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
            cost+=np.sum(((rows[:,indices]-base[indices])/ranges)**2,1)*1.58
            if not np.isfinite(cost).all():raise ValueError('bad proposal')
            j=int(np.argmin(cost))
            # A rejected center can fall back to row zero.
            blocks=[np.vstack(b)/np.sqrt(len(b)) for b in zip(*blocks)]
            med=(parent[indices]-base[indices])/ranges
            candidates=propose(blocks,amp,d,med[subset],np.ones(d))
            step=np.zeros((len(keep),len(table)))
            if g%2:selection=keep
            else:selection=[2,3,4,9,10,11,13,15,17,22,27,30]
            level=np.array([.81,.59,.42,1.16,1.23,.48,.26,.79,.34,.91,.48,.64])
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
    p.add_argument('--mode',default='both',choices=['early','late','both','main'])
    p.add_argument('--focus',default='regular',choices=['regular','late'])
    p.add_argument('--parent',default='637a:291')
    p.add_argument('--source',type=Path,default=Path('experiments/s554b.json'))
    p.add_argument('--scenes',nargs='+',default=['flat','seat0','seat4','seat8'])
    p.add_argument('--workers',type=int,default=5);p.add_argument('--ticks',type=int,default=161)
    p.add_argument('--gens',type=int,default=27);p.add_argument('--seed',type=int,default=6997712)
    p.add_argument('--dims',type=int,default=21)
    p.add_argument('--radius',type=float,default=.091)
    main(p.parse_args())
