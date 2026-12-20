"""Reduce fast lateral drift, translation ripple and trunk excitation together.

Use independent continuations of moving trials. Estimate a central response
for each periodic and contact variable, partially subtract the measured
loss due to changes in contact timing and re-evaluate joint updates before
accepting them. All references at a given iteration see the same prefix.
"""
import argparse,time
from pathlib import Path
import numpy as np,torch,multiprocessing as mp
from .fit618 import (session,graph,C,read,sha,save,Pool,lat,scenarios,KEYS,
                     spectral,warm,trial,boot,frequencies,good,root,objective)

def column_weights(a):
    table=frequencies(a)
    table.update(
        shift=.0063,shift_f=.0042,swing=.017,width=.021,lead=.0039,load=.028,
        round_step=.036,round_lift=.056,round_load=.042,extend=.00041,
        lift=.00037,shape=.085,roll_d=.012,roll_k=.055,yaw_d=.0073,
        d_vel=.084,d_acc=.06,rate=.032,k_bias=.0034,sag=.036,
        clear_force=.012,clear_roll=.095,clear_stance=.00081,clear_lift=.00027,
        clear_transfer=.014,path_load=.092,cadence_load=.09,
        pitch_f=5.4,pitch_v=1.8,roll_f=7.7,roll_v=1.05,
        guide_floor=.04,guide_twist=.0042,guide_rate=.0063,
        guide_start=.003,guide_fade=.058)
    # Frequency, feedback memory, scope and high speed recovery are fixed.
    return {k:v for k,v in table.items() if k in KEYS}

def loss(z,burn,a):
    parts,q,stats=objective(z,burn,a)
    h=z[burn:].astype('d')
    x,y,w=h[:,:,0],h[:,:,1],h[:,:,2]
    wx,wy=h[:,:,6],h[:,:,7]
    n=len(x)
    fx,fy,fw=[spectral.amplitudes(v)for v in (x,y,w)]
    gy=np.vstack((spectral.amplitudes(wx),spectral.amplitudes(wy)))
    harmonic=np.tile(np.array([.66,1.,.8,.96,.79,1.,.78,.78]),2)[:,None]
    trans=np.vstack([harmonic*fy/.00091,fx/.00212,
                  (y-.05)/(.0024*np.sqrt(n)),np.diff(y,axis=0)/(.0036*np.sqrt(n)),
                  good((y-.05)**2-.022**2)*.74,good(.029-y.min(0))/.003])
    turn=np.vstack([fw/.008,gy/.014,np.diff(w,axis=0)/(.037*np.sqrt(n))])
    # Preserve loading on the lightly driven front wheel even though
    # it is only a small component of total actuator torque.
    torque=np.sqrt(h[:,:,12:28].mean(0))
    hotter=good(torque-torque[0])
    body=np.array([.085,.085,.09,.009]*4)
    mark=np.vstack([hotter.T/body[:,None]*2.,hotter[:,7]/.00055])
    u,v,r,f=parts
    parts=[np.vstack((trans,u*.64)),np.vstack((turn,v*.82)),r*.97,np.vstack((f,mark))]
    quality=q*.81
    ripple=stats[:,0];roll=stats[:,6]
    gap=stats[:,12]
    def up(t):return good(t-t[0])
    prop=1. if a.mode=='balance'else (.81 if a.mode=='quiet' else 1.49)
    quality+=prop*(ripple*47821+stats[:,1]*16062+root(x)*15455+
          root(np.diff(y,axis=0))*10758+stats[:,8]*5433)
    quality+=roll*4864+up(stats[:,7])*11392+up(roll)*14521+up(stats[:,8])*4964
    quality+=hotter.sum(1)*287+hotter[:,3::4].sum(1)*3254+hotter[:,7]*27721
    quality+=good(1.92-gap)*297+good(1.77-gap)*2802
    quality+=good(np.abs(stats[:,3]-.05)-.00144)*31537
    return parts,quality,stats

def propose(parts,amp,d,delta,scale):
    raw=[]
    for block in parts:
        v=block[:,1];inc=block[:,2:d+2];dec=block[:,2+d:2+2*d]
        jac=(inc-dec)*(.5/amp)
        nonlinear=((inc+dec)*.5-v[:,None])/amp
        raw.append((jac.T@jac,jac.T@v,(nonlinear**2).sum(0)))
    choices=[]
    for weights in [(1.,.67,.62,.79),(1.,1.,1.,1.),(1.,.77,1.8,2.26),
                    (1.65,.33,.31,.39),(1.,1.3,.97,.5),(1.,.23,.6,1.5)]:
        H,g,h=[sum(w*v[j]for w,v in zip(weights,raw))for j in range(3)]
        for prior,damp,cap,rate in ((.071,1.1,.81,1.),(.086,.39,.58,.52),(.029,.124,.79,.85),
                  (.018,.025,1.22,.74),(.022,.51,.33,.37),(.141,.67,.21,.28)):
            reg=prior*scale
            du=np.linalg.solve(H+np.diag(reg+damp*h),-g-.19*reg*delta)
            choices.append(du*min(rate,cap/(abs(du).max()+1.e-9)))
    return np.stack(choices)

def solve(a):
    torch.set_num_threads(1);tic=time.monotonic()
    lat.context=scenarios.world
    out=Path('experiments/stage632')/a.name
    out.mkdir(parents=True,exist_ok=False)
    seed=np.random.default_rng(a.seed)
    pool=Pool(a.source);base=pool.base.copy();parent=base.copy()
    spectral.frequency=float(base[KEYS.index('freq')])
    table=column_weights(a)
    idx=np.array([KEYS.index(k)for k in table])
    limits=np.array(list(table.values()))
    d=a.dims;first=d*2+2;extra=22;size=first+extra
    weights=np.array([1.8 if k.startswith(('path_slide','cadence_together','cadence_twist','path_turn'))else
          1.36 if k.startswith(('path_','cadence_')) else 1.12 if k.startswith('clear_') else .91 if k[-1].isdigit() else 1.63 for k in table])
    reg=np.array([.74+.029*int(k[-1])**2 if k[-1].isdigit()else 1.29 for k in table])
    penalty=reg*reg
    model=graph() if a.native=='ort'else C/a.native
    if a.native!='ort':
        verified=read(model/(a.verified+'.json'))
        assert verified['compiled']==sha(model/'model.so')and verified['runner']==sha(Path('build/native613.so'))
        assert verified['inputs']==sha(model/'spec.json')and sum(t[2] for t in verified['tests'])>=9000
    spec=dict(source=str(a.source),sha=sha(a.source),policy=str(a.policy),policy_sha=sha(a.policy),
          mode=a.mode,dims=d,table=table,groups=a.groups,ticks=a.ticks,burn=a.burn,seed=a.seed,
          radius=a.radius,gens=a.gens,repeat=a.repeat,all_modes=a.all,native=a.native,verified=a.verified,
          controller=sha(Path('s10/control.py')),script=sha(Path(__file__)))
    save(out/'plan.json',spec)
    stock=lat.b.policy_session(a.policy)
    fast=session(model)
    class Check:
        def run(self,unused,feed):
            y=stock.run(None,feed)[0]
            est=fast.run(None,dict(par=base[None],**feed))[0]
            np.testing.assert_array_equal(est,y)
            return [est]
    worlds={}
    for combo in a.groups:
        for key in combo.split(','):
            if key not in worlds:
                label,k=key.split('@');off=int(k)
                worlds[key]=warm(lat.load_world(label,off+a.ticks),Check(),off)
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
            cost=val.mean(0)+.39*val.max(0)+.14*val[0]+regterm*2.1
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
    p.add_argument('--source',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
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
