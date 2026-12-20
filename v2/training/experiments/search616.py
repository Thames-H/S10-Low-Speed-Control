"""Local closed-loop search of the first three support transfers.

Any fitted parameter set must re-enter from a cold start for screening.
The optional accelerated path validates the parent with the deployed
one-row ORT policy on every tick, before running the first generation.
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
    h=history.astype('d')
    x,y,w=[h[:,:,j]for j in range(3)]
    angle=w.cumsum(0)*.02
    pos=(x*np.cos(angle-.01*w)-y*np.sin(angle-.01*w)).cumsum(0)*.02
    zh=y[cut:];a=angle[cut:];xp=pos[cut:]
    n=len(a)**-.5
    wx,wy=h[cut:,:,6],h[cut:,:,7]
    gyro=np.hypot(wx,wy);dv=h[cut:,:,9]
    force=np.sqrt(h[:,:,12:28].mean(0))
    def change(q):return q-q[:,:1]
    def high(q):return good(q-q[0])
    def low(q):return good(q[0]-q)
    def peak(q):return abs(q).max(0)
    def lag(q,t):
        u=np.r_[np.zeros_like(q[:1]),q.cumsum(0)]
        return (u[t:]-u[:-t])/t
    def r(q):return root(q)
    m=lag(zh,10);f=lag(zh,5)
    floor=m.min(0);short=f.min(0);bottom=zh.min(0);top=zh.max(0)
    yaw=peak(a);absx=peak(xp)
    # Both per-tick and window constraints retain the previous signed speed.
    tracking=np.vstack((n*(zh-.05)/.0043,n*change(zh)/.0063,n*np.diff(zh,axis=0)/.011,
              n*good(.021-zh)/.00098,n*good(zh-.079)/.0012,
              n*good(.024-f)/.0018,n*good(.028-m)/.00192,
              low(floor)/.0021,low(bottom)/.0034,high(top)/.0047,
              change(xp[-8:])/.0059,change(a[-8:])/.013))
    course=np.vstack((n*a/.00192,n*good(abs(a)-.0078)/.0004,
             n*w[cut:]/.015,n*x[cut:]/.0059,n*xp/.00179,
             n*good(abs(xp)-.0046)/.00063,high(absx)/.0012,
             good(yaw-.0093)/.00085,r(w[cut:])/.0129,
             high(r(x[cut:]))/.0021,peak(w[cut:])/.054))
    comfort=np.vstack((n*dv/.083,n*gyro/.06,high(r(dv))/.00178,
             high(r(gyro))/.0028,n*wx/.081,n*wy/.064))
    torque=np.vstack((high(force).T/.029,high(force[:,7])/.00058,
             high(force[:,6])/.008,high(force[:,5])/.007,force[:,7]/.0072))
    movement=r(zh-.05)*5284+r(np.diff(zh,axis=0))*3027
    movement+=low(short)*4172+low(floor)*6618+low(bottom)*4051+high(top)*4447
    movement+=good(.008-bottom)*20057+good(.024-floor)*7584+good(.017-short)*6793
    motion=yaw*37178+r(a)*14788+r(w[cut:])*3218+peak(w[cut:])*1028
    motion+=absx*7844+r(xp)*4173+r(x[cut:])*3481+high(absx)*15826
    motion+=good(yaw-.0116)*12704+high(yaw)*7096
    ride=high(r(gyro))*7492+high(r(dv))*11213+r(gyro)*1733+r(dv)*1729
    heat=high(force[:,7])*33279+high(force[:,5])*1370+high(force[:,6])*1571+high(force).sum(1)*143
    metrics=np.vstack((peak(angle),yaw,r(a),absx,r(w[cut:]),bottom,top,short,floor,r(gyro),r(dv),
             force[:,5],force[:,6],force[:,7],r(zh-.05),r(x[cut:]))).T
    # At rest the first few ticks differ substantially by start. Compare
    # minima after motion has begun and retain early signed progress.
    yaw2=peak(angle[38:])
    pace=zh[21:] if cut==0 else zh
    absw=abs(w[cut:])
    front=np.sqrt(h[:,:,19])
    launch=lag(y[31:],10)
    short=lag(y[31:],5)
    drift_l=r(np.diff(pace,axis=0))
    signal=peak(w[cut:])
    torque=np.vstack((torque,.92*n*front/.00195,force[:,7]/.00204,
                high(force[:,6])/.0074,high(force[:,5])/.0086))
    course=np.vstack((course,n*a/.0025,n*good(abs(a)-.0084)/.00036,
             yaw2/.00083,n*absw/.0097,peak(absw)/.036))
    tracking=np.vstack((tracking,n*good(.024-pace)/.00135,
             n*good(pace-.081)/.00127,n*np.diff(pace,axis=0)/.00814))
    ride+=high(r(gyro))*3744+high(r(dv))*7626+r(dv)*3106+r(gyro)*2010
    heat+=high(force[:,7])*28546+21149*force[:,7]+high(force[:,6])*5349
    movement+=low(launch.min(0))*5511+low(short.min(0))*6574+high(drift_l)*5117
    movement+=good(-y.min(0))*150000+good(.014-pace.min(0))*6221+high(top)*4375
    motion+=r(w[cut:])*5972+signal*655+good(yaw2-.0095)*14744
    course_gain,pace_gain,ride_gain,heat_gain={
        'direction':(1.78,.97,.73,.79),'body':(.73,1.34,1.83,.84),
        'heat':(.72,1.,.97,4.2),'smooth':(.87,2.43,1.32,.73)}[focus]
    cost=motion*course_gain+movement*pace_gain+ride*ride_gain+heat*heat_gain
    m=[tracking*pace_gain,course*course_gain,comfort*ride_gain,torque*heat_gain]
    return m,cost,metrics

def profile(a):
    p={}
    def spline(prefix,fields,low,high):
        for k,v in fields.items():
            for i in range(low,high):
                p[f'{prefix}_{k}_{i:02d}']=v
    if a.mode=='opening':
        spline('begin',dict(heading=.0021,roll=.024,steer=.035,slide=.00132),3,21)
        spline('lat',dict(spin=.00157,steer=.031),3,14)
    elif a.mode=='exchange':
        spline('exchange',dict(shift=.00136,twist=.0021,spread=.00135,diagonal=.00116,front=.00122),0,24)
        spline('lat',dict(steer=.028,spin=.0017,drive=.023),9,20)
    elif a.mode=='level':
        spline('begin',dict(lean=.00143,load=.00124,press=.00154,front=.00146,steer=.023),0,23)
        spline('press',dict(rim=.024,abduct=.0014,thigh=.0019,bend=.00177),0,27)
    elif a.mode=='glide':
        spline('lat',dict(glide=.00152,spin=.0013,steer=.024,drive=.022,tilt=.00152),1,20)
        spline('begin',dict(heading=.00167,steer=.023,slide=.00114),1,23)
    elif a.mode=='rim':
        spline('press',dict(rim=.035),0,27)
        spline('lat',dict(steer=.026,drive=.021),0,20)
        spline('begin',dict(roll=.016,steer=.027),1,23)
    return p

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage616')/a.name
    dest.mkdir(exist_ok=False,parents=True)
    pool=Pool(a.source);base=pool.base;parent=base.copy()
    table=profile(a);indices=np.array([KEYS.index(k)for k in table])
    ranges=np.array(list(table.values()))
    steps=round(50.*max(base[KEYS.index('entry')],base[KEYS.index('rise')]))
    if steps!=130 or (a.cut and (a.mode!='exchange' or a.cut>43)) or a.ticks<86:raise ValueError('incorrect support')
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
            weight=np.array([1.86 if any(j in k for j in ('spin','twist','heading','rim')) else 1.27 if 'steer'in k else .91 for k in table])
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
            cost=val.mean(0)+.31*val.max(0)+.25*val[0]+good(metric[:,:,1].max(0)-.0126)*9890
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
                'dx',metric[:,j,3].round(5).tolist(),'min200',metric[:,j,8].round(5).tolist(),
                'sec',round(time.monotonic()-tic,1),flush=True)
    pool.store(dest.parent/(a.name+'.json'),plan=spec)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='ort')
    p.add_argument('--verified')
    p.add_argument('--mode',default='opening',choices=['opening','exchange','level','glide','rim'])
    p.add_argument('--focus',default='direction',choices=['direction','body','heat','smooth'])
    p.add_argument('--offset')
    p.add_argument('--source',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',default=['flat','seat0','seat4','seat8'])
    p.add_argument('--workers',type=int,default=5);p.add_argument('--ticks',type=int,default=161)
    p.add_argument('--gens',type=int,default=27);p.add_argument('--seed',type=int,default=6997712)
    p.add_argument('--cut',type=int,default=0);p.add_argument('--dims',type=int,default=21)
    p.add_argument('--radius',type=float,default=.091)
    main(p.parse_args())
