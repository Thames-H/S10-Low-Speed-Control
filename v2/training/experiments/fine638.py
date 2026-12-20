"""Fit steady sideways motion at 2.5 cm/s with unscaled feedback.

The same observation, target history and actuator limits are used as in
the 5 cm/s search. Use a separate set of weights for the low command.
"""
import argparse,copy,time
from pathlib import Path
import numpy as np,torch,multiprocessing as mp
from .fit618 import (session,graph,read,sha,save,Pool,lat,scenarios,KEYS,
                     spectral,trial,boot,frequencies,good,root)
from .eval414 import matrix
from .ease632 import column_weights,propose
C=Path('experiments/stage635')

def starting(a):
    pool=Pool(a.source)
    name,i=a.parent.split(':')
    path=Path('experiments')/('stage'+name[:3])/(name+'.json')
    base=matrix(read(path))[int(i)].copy()
    pool.add(base,parent=a.parent,bank_sha=sha(path))
    return pool,base

def verify(a):
    model=graph() if a.native=='ort'else C/a.native
    if a.native!='ort':
        verified=read(model/(a.verified+'.json'))
        assert verified['compiled']==sha(model/'model.so')and verified['runner']==sha(Path('build/native613.so'))
        assert verified['inputs']==sha(model/'spec.json')
        assert verified['source']==sha(C/'dev.onnx')
        assert sum(t[2] for t in verified['tests'] if t[0].endswith(':0.025'))>=9000
    return model

def warm(start,actor,par,k):
    init,noises,ref=start
    sim=init.batch([0],1);sim.obs[0,7]=.025
    for i in range(k):
        act=actor.run(None,{'obs':sim.obs+noises[i:i+1],'par':par[None]})[0]
        row=sim.step(act)
        if row[0,46] or not np.isfinite(row).all():raise ValueError('invalid warm state')
    out=copy.copy(init)
    out.starts=[copy.copy(sim.ds[0])];out.obs=sim.obs.copy()
    fresh=out.batch([0],1)
    act=actor.run(None,{'obs':sim.obs+noises[k:k+1],'par':par[None]})[0]
    np.testing.assert_array_equal(sim.step(act),fresh.step(act))
    np.testing.assert_array_equal(sim.obs,fresh.obs)
    return out,noises[k:],ref[k:]

def loss(z,burn,a):
    h=z[burn:].astype('d');n=len(h);c=1./np.sqrt(n)
    x,y,w=h[:,:,0],h[:,:,1],h[:,:,2]
    wx,wy=h[:,:,6],h[:,:,7]
    angle=.02*np.cumsum(w,axis=0)
    dx=.02*np.cumsum(x-y*(angle-.01*w),axis=0)
    def top(v):return abs(v).max(0)
    def rise(v):return good(v-v[0])
    def rolling(v,k):
        q=np.concatenate([np.zeros_like(v[:1]),v.cumsum(0)],0)
        return (q[k:]-q[:-k])/k
    fx,fy,fw=[spectral.amplitudes(v)for v in (x,y,w)]
    gy=np.vstack((spectral.amplitudes(wx),spectral.amplitudes(wy)))
    dy=np.diff(y,axis=0)
    mean=y.mean(0);error=y-.025;minimum=y.min(0)
    p=rolling(y,10)
    low=p.min(0)
    trans=np.vstack([fy/.00112,fx/.00315,c*error/.00152,c*dy/.0027,
                    c*good(.012-y)/.00046,c*good(y-.046)/.00062,
                    c*(p-.025)/.00153,good(.009-low)/.0013,
                    good(.004-minimum)/.00128,(mean-.025)/.00031])
    turn=np.vstack([fw/.0095,gy/.014,c*np.diff(w,axis=0)/.046,
                    c*angle/.0039,c*dx/.0025,c*w/.017,c*x/.0094])
    torque=np.sqrt(h[:,:,12:28].mean(0));inc=good(torque-torque[0])
    weight=np.array([.069,.074,.089,.007]*4)
    effort=np.vstack([inc.T/weight[:,None],torque[:,7]/.0058,inc[:,7]/.00079,
                    inc[:,6]/.0079,inc[:,5]/.009])
    foot=h[:,:,48:52]*1000.
    clearance=np.quantile(foot,.95,axis=0)
    shortest=clearance.min(1)
    force=h[:,:,52:56];peak=force.max((0,2))
    slip=h[:,:,56:60].sum((0,2))*1000./force.sum((0,2)).clip(min=.1)
    pace=force.sum(2);pressure=pace.std(0)
    gyro=np.hypot(wx,wy);dv=h[:,:,9]
    stance=np.vstack([c*gyro/.013,c*dv/.038,c*np.diff(dv,axis=0)/.071,
                rise(root(dv))/.0039,rise(root(gyro))/.0024,c*(pace-pace.mean(0))/8.,
                good(1.64-clearance).T/.078,good(1.59-shortest)/.07,
                rise(pressure)/.92,rise(peak)/7.,rise(slip)/1.52])
    tracking=y.std(0)*68471+p.std(0)*23721+root(dy)*11336+abs(mean-.025)*114875
    tracking+=root(good(.009-y))*73576+root(good(y-.047))*56393
    tracking+=good(.004-minimum)*22761+good(.012-low)*19198
    course=root(x)*7657+root(w)*5696+top(angle)*4327+top(dx)*7452
    motion=root(gyro)*6167+root(dv)*5124+root(np.diff(dv,axis=0))*1902
    motion+=rise(root(gyro))*12084+rise(root(dv))*13726+rise(pressure)*7.65+rise(peak)*.78
    hot=torque[:,7]*20668+inc[:,7]*52368+inc[:,6]*2878+inc[:,5]*4102+inc.sum(1)*549
    hot+=rise(slip)*9.6+good(1.66-shortest)*451+good(1.39-shortest)*1209
    wt=[1.,.96,1.,1.] if a.mode=='balance'else ([.84,1.,1.55,1.4] if a.mode=='quiet'else[1.42,.75,.81,1.07])
    quality=tracking*wt[0]+course*wt[1]+motion*wt[2]+hot*wt[3]
    stats=np.stack([y.std(0),p.std(0),root(dy),mean,minimum,y.max(0),root(gyro),root(dv),
                    root(w),root(x),top(angle),top(dx),shortest,slip,pressure,peak,
                    torque[:,5],torque[:,6],torque[:,7],low],axis=1)
    return [v*w for v,w in zip((trans,turn,stance,effort),wt)],quality,stats

def solve(a):
    torch.set_num_threads(1);tic=time.monotonic()
    lat.context=scenarios.world
    out=Path('experiments/stage638')/a.name
    out.mkdir(parents=True,exist_ok=False)
    seed=np.random.default_rng(a.seed)
    pool,base=starting(a);parent=base.copy()
    spectral.frequency=float(base[KEYS.index('freq')])
    table=column_weights(a)
    table.update(y_gain=.082,y_damp=.026,estimate=.0195,loop=.0035,cruise_stroke=.031,
                 side_speed_limit=.0045,offset=.009,shift_f=.005,ff_x=.01)
    idx=np.array([KEYS.index(k)for k in table])
    limits=np.array(list(table.values()))
    d=a.dims;first=d*2+2;extra=22;size=first+extra
    weights=np.array([1.8 if k.startswith(('path_slide','cadence_together','cadence_twist','path_turn'))else
          1.36 if k.startswith(('path_','cadence_')) else 1.12 if k.startswith('clear_') else .91 if k[-1].isdigit() else 1.63 for k in table])
    reg=np.array([.74+.029*int(k[-1])**2 if k[-1].isdigit()else 1.29 for k in table])
    penalty=reg*reg
    model=verify(a)
    spec=dict(source=str(a.source),sha=sha(a.source),parent=a.parent,
          mode=a.mode,dims=d,table=table,groups=a.groups,ticks=a.ticks,burn=a.burn,seed=a.seed,
          radius=a.radius,gens=a.gens,repeat=a.repeat,all_modes=a.all,native=a.native,verified=a.verified,
          controller=sha(Path('s10/control.py')),script=sha(Path(__file__)))
    save(out/'plan.json',spec)
    fast=session(model)
    worlds={}
    for combo in a.groups:
        for key in combo.split(','):
            if key not in worlds:
                label,k=key.split('@');off=int(k)
                worlds[key]=warm(lat.load_world(label,off+a.ticks,.025),fast,base,off)
    print(a.name,'checked',list(worlds),len(table),round(time.monotonic()-tic,2),flush=True)
    moves=seed.normal(size=(extra,len(idx)))*.003
    speed=np.zeros_like(moves[0])
    weight_history=weights.copy()
    with mp.get_context('fork').Pool(a.workers,initializer=boot,initargs=(model,worlds))as jobs:
        for g in range(a.gens):
            labels=a.groups[(g//a.repeat)%len(a.groups)].split(',')
            subset=seed.choice(len(idx),d,replace=False,p=weight_history/weight_history.sum())
            amp=a.radius*(1.-.61*g/a.gens)*[1.,.51,.21,1.36,.65,.31,.092,.77][g%8]
            rows=np.repeat(parent[None],size,axis=0);rows[0]=base
            perturb=np.zeros((size,len(idx)))
            perturb[2:2+d,subset]=np.eye(d)*amp
            perturb[2+d:first]=-perturb[2:2+d]
            perturb[first:]=moves
            rows[2:,idx]=np.clip(parent[idx].astype('d')+perturb[2:]*limits,pool.lo[idx],pool.hi[idx])
            h={label:np.empty((a.ticks,size,64),'f')for label in labels}
            tasks=[(j,label,p)for j,p in enumerate(rows)for label in labels]
            for label,j,measure in jobs.imap_unordered(trial,tasks):h[label][:,j]=measure
            b=[];summaries=[];scores=[]
            for name in labels:
                parts,cost,summary=loss(h[name],a.burn,a)
                b.append(parts);summaries.append(summary);scores.append(cost-cost[0])
            value=np.stack(summaries);val=np.stack(scores)
            regterm=(((rows[:,idx]-base[idx])/limits)**2*penalty).sum(1)
            cost=val.mean(0)+.39*val.max(0)+.14*val[0]+regterm*1.36
            if not np.isfinite(cost).all():raise ValueError('invalid cost')
            j=int(np.argmin(cost))
            # A small range of damping terms guards against changed contact times.
            space=[np.vstack(m)/np.sqrt(len(m))for m in zip(*b)]
            delta=(parent[idx]-base[idx])/limits
            steps=propose(space,amp,d,delta[subset],penalty[subset])
            # Track columns with repeated improvements without dropping the others.
            gains=cost[1]-np.minimum(cost[2:2+d],cost[2+d:first])
            weight_history[subset]=.78*weight_history[subset]+.22*weights[subset]*(1.+np.clip(gains/14.,-.48,2.7))
            shift=(rows[j,idx]-parent[idx])/limits
            keep=seed.choice(len(steps),extra-5,replace=False)
            levels=np.array([.45,.77,1.,.71,.84,.38,.65,.86,1.21,.57,.23,.17,1.48,.65,.48,.16,.85])
            moves.fill(0.)
            moves[:len(keep),subset]=steps[keep]*levels[:,None]
            moves[:len(keep)]-=shift
            speed=.42*speed+.73*shift
            top=2+np.argsort(cost[2:first])[:5]
            moves[-5]=.65*shift if j!=1 else perturb[top[0]]*.41
            moves[-4]=-.47*shift if j!=1 else perturb[top[1]]*.39
            moves[-3]=speed
            moves[-2]=.57*perturb[top[:3]].sum(0)-shift
            moves[-1]=.34*perturb[top].sum(0)-shift
            parent=rows[j].copy()
            for k in dict.fromkeys([*np.argsort(cost)[:4],np.argmin(cost+value[:,:,0].mean(0)*27603),
                    np.argmin(cost+value[:,:,6].mean(0)*12209),np.argmin(cost+value[:,:,9].mean(0)*34475)]):
                pool.add(rows[k],round=g,row=int(k))
            np.savez_compressed(out/f'round-{g:03d}.npz',cost=cost,domains=val,metrics=value,
                    values=rows[:,idx],best=j,subset=subset)
            means=value[:,j].mean(0)
            print(g,j,round(cost[j],2),labels,'ripple gyro dv yaw-rate clearance',
                  means[[0,6,7,8,12]].round(5).tolist(),'vel',round(means[3],5),'sec',
                  round(time.monotonic()-tic,2),flush=True)
    pool.store(out.parent/(a.name+'.json'),plan=spec)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--source',type=Path,default=Path('experiments/s554b.json'));p.add_argument('--parent',default='637a:291')
    p.add_argument('--native',default='ort');p.add_argument('--verified')
    p.add_argument('--groups',nargs='+',default=['flat@308,seat0@295','flat@308,seat8@322','flat@281,seat4@299'])
    p.add_argument('--mode',choices=['travel','quiet','balance'],default='balance')
    p.add_argument('--seed',type=int,default=133067)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--dims',type=int,default=26)
    p.add_argument('--gens',type=int,default=60);p.add_argument('--ticks',type=int,default=165)
    p.add_argument('--burn',type=int,default=48);p.add_argument('--radius',type=float,default=.106)
    p.add_argument('--repeat',type=int,default=4);p.add_argument('--all',action='store_true')
    args=p.parse_args()
    if args.ticks-args.burn<100 or args.burn<25:raise ValueError('insufficient period')
    solve(args)
