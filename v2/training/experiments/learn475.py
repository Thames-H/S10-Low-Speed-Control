"""Reduce backward steps at startup using measured finite impulse responses.

For each cubic knot in an entry action perturb the deployed coefficient
in both directions on identical simulated plants. Fit a local linear model
of the time traces, attenuate delayed responses across contact switches
and solve regularized tracking problems. Run every proposal in the next
iteration. Only an actually replayed proposal can advance the gait.
"""
from pathlib import Path
import time
import numpy as np
import argparse
import torch
from . import lateral411 as lat,reshape463 as fit
from .lateral411 import KEYS,CONFIG,sha,save,load_params
from .joint415 import Pool
from s10.control import ENTRY_LIMITS,ENTRY_KNOTS,ENTRY_END

STEPS=dict(slide=.0045,heading=.0036,lean=.006,load=.005,front=.0037,press=.0037,
           roll=.062,steer=.049)
def probe(h,d,time,settings,cold):
    # h has mean body velocities, measured gyro, peak servo changes and
    # sub-step mean squared torques. The request is 0.05 m/s in body y.
    n,m,dim=h.shape
    xy=(h[:,:,0]+1j*h[:,:,1])
    yaw=np.cumsum(h[:,:,2],axis=0)*.02
    z=(xy*np.exp(1j*(yaw-.01*h[:,:,2]))).cumsum(0)*.02
    y=h[:,:,1];unit=np.arange(1,n+1)[:,None]*.02
    desired=.05*(1.-np.exp(-unit/.045))
    dv=y-desired
    def avg(v,n):
        u=np.vstack([np.zeros_like(v[:1]),v.cumsum(0)])
        a=np.arange(1,len(u))
        return (u[a]-u[np.maximum(a-n,0)])/np.minimum(a,n)[:,None]
    def block(*items):
        return np.stack(items,axis=2).transpose(0,2,1)
    stress=1. if cold else .58
    move=block(dv/.026,avg(dv,5)/.021,(avg(dv,16))/.016,
          np.minimum(0.,y-.008)/.011,np.minimum(0.,avg(y,5)-.009)/.0095,
          np.maximum(0.,y-.091)/.021,np.cumsum(dv,axis=0)*.02/.009)
    turn=block(h[:,:,2]/.102,stress*yaw/.011,xy.real/.024,stress*z.real/.006)
    ride=block(h[:,:,6]/.123,h[:,:,7]/.094,h[:,:,9]/.175,h[:,:,47]/.061,
          np.diff(y,axis=0,prepend=y[:1])/.039)
    smooth=block(np.sqrt(h[:,:,19])/.034,np.sqrt(h[:,:,17])/.64,
          np.sqrt(h[:,:,18])/3.15,np.sqrt(h[:,:,12])/5.1,h[:,:,10]/9.,h[:,:,11]/8.)
    # Earliest affected sample follows from compact spline support.
    # Bracketing neighboring contact impulses are retained. A decaying
    # weight limits extrapolating from a late change of contact order.
    idx=np.arange(n)[:,None]
    distance=idx-time[None]
    window=np.where(distance<0.,1.,.19+.81*np.exp(-np.maximum(0.,distance-13.)/30.))
    results=[]
    for sig in (move,turn,ride,smooth):
        base=sig[:,:,1]
        pos=sig[:,:,2:2+d]
        neg=sig[:,:,2+d:2+2*d]
        a=.5*(pos-neg)/settings
        e=(.5*(pos+neg)-base[:,:,None])/settings
        a=(a*window[:,None,:]).reshape(-1,d)
        e=(e*window[:,None,:]).reshape(-1,d)
        w=1./n
        results.append((w*a.T@a,w*a.T@base.ravel(),w*(e**2).sum(0)))
    return results

def merit(h,m,world):
    # A response should be sustained, not simply a pulse of lateral
    # acceleration. Bound the worst interval as well as mean progress.
    y=h[:,:,1];n=len(y);x=y.cumsum(0)*.02
    yaw=h[:,:,2].cumsum(0)*.02
    drift=((h[:,:,0]+1j*y)*np.exp(1j*(yaw-.01*h[:,:,2]))).real.cumsum(0)*.02
    def rms(q):return np.sqrt((q**2).mean(0))
    def top(q):return abs(q).max(0)
    def of(k):return m[k]
    def pos(q):return np.maximum(q,0.)
    cm=world=='flat'
    calm=cm or world.startswith('seat')
    d5=(x[4:]-np.vstack([x[:1]*0.,x[:-5]]))*10.
    lag=np.maximum.accumulate(x,axis=0)-x
    peak1=top(yaw);peakx=top(drift)
    load=np.sqrt(h[:,:,19].mean(0))
    hip=np.sqrt(h[:,:,17].mean(0))
    wm=(x[:min(130,n)]-.001*np.arange(1,min(130,n)+1)[:,None])
    def excess(z):return pos(z-z[1])
    q=top(wm)*1747+abs(x[49]-.05)*2027+abs(x[99]-.1)*1027+abs(m['mean']-.05)*1314
    q+=rms(y-.05)*1753+lag.max(0)*4632+pos(.013-m['half'])*1363+pos(.024-m['minimum'])*1172
    q+=peak1*1063+peakx*1428+excess(peak1)*1812+excess(peakx)*2237
    q+=m['gyro']*287+excess(m['gyro'])*1153+m['dv']*358+excess(m['dv'])*1887
    q+=m['yawrate']*185+excess(m['yawrate'])*372+excess(m['power'])*10+excess(m['peak'])*12
    q+=load*663+excess(load)*3211+excess(hip)*513+excess(m['effort'])*163
    if calm:
        q+=pos(-y).sum(0)*65+pos(.001-y.min(0))*485+pos(.009-d5.min(0))*1038
        q+=pos(.015-m['min02'])*1347+np.mean(pos(.005-y),0)*4102
        q+=pos(peak1-.013)*2514+pos(peakx-.005)*3566+load*2231+hip*37
        q+=pos(m['gyro']-.115)*871+pos(m['dv']-.129)*1273
        q+=excess(m['excess'])*1091+excess(top(h[:,:,1]-.05))*146
        if cm:q+=pos(-y).sum(0)*81+pos(.002-y.min(0))*468
    else:
        q+=pos(.005-m['half'])*2637+pos(.014-m['minimum'])*2451+pos(peak1-.055)*1984
    return q+1.e5*(1.-m['upright'])

def solve(probes,regular,x,shift):
    # Pool Jacobian information for the paired worlds, then solve with
    # different weights for ripple, heading, vibration and wheel load.
    q=[]
    for weights in ([1.5,.57,.69,.71],[1.,1.,1.,1.],[1.17,1.2,1.31,2.84],
                    [.84,1.9,.87,1.24],[2.11,.38,.48,.34]):
        A,b,c=[sum(w*z[j] for w,z in zip(weights,probes))for j in range(3)]
        for ridge,damp,gain,limit in [(.031,.48,.88,.73),(.011,.19,1.,1.06),(.0019,.069,.76,1.48),
                                       (.004,.22,.39,.55)]:
            reg=ridge*(regular*1.8+np.eye(len(A)))
            mat=A+np.diag(damp*c)+reg
            step=np.linalg.solve(mat,-b-reg@x*.46)
            step*=min(gain,limit/max(1.e-8,abs(step).max()))
            q.append(shift+step)
    return q

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);lat.context=fit.world
    tic=time.monotonic()
    dst=Path('experiments/stage475')/a.name
    dst.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(a.seed)
    fields=a.fields;end=a.knots
    keys=[f'begin_{field}_{i:02}'for field in fields for i in range(end)]
    span=np.array([STEPS[field]for field in fields for _ in range(end)])
    indices=[KEYS.index(k)for k in keys]
    d=len(indices);n=2+2*d+20
    source=load_params(a.source)[1].numpy()
    fixed=load_params(lat.START)[1].numpy()
    lo,hi=np.array([CONFIG[k][:2]for k in keys]).T
    duration=source[KEYS.index('entry')]
    ticks=np.tile(np.arange(end)/(ENTRY_KNOTS-1),len(fields))*50.*duration*ENTRY_END
    # Coefficient-space roughness penalty preserves smooth interpolation.
    D=np.diff(np.eye(end),axis=0,n=2)
    regular=np.kron(np.eye(len(fields)),D.T@D)
    bank=Pool(a.source)
    plan=dict(name=a.name,axis=1,keys=keys,span=span.tolist(),controller=sha(Path('s10/control.py')),
        source=str(a.source),sha=sha(a.source),anchor=sha(lat.START),seed=a.seed,
        steps=a.ticks,scenes=a.scenes,total=a.gens,actors=n,code=sha(Path(__file__)))
    save(dst/'plan.json',plan)
    driver=lat.make_dynamic(n);worlds={}
    center=source.copy()
    moves=rng.normal(size=(20,d))*.052
    for g in range(a.gens):
        base=center[indices].astype('d')
        radius=a.radius*(.51+.49*np.cos(np.pi*.476*g/max(1,a.gens-1))**2)
        pert=np.eye(d)*radius
        delta=np.concatenate((pert,-pert,moves))
        params=np.repeat(center[None],n,axis=0)
        params[0]=fixed
        params[2:,indices]=np.clip(base+span*delta,lo,hi)
        blocks=[];scores=[];save_rows=[]
        names=['flat',a.scenes[g%len(a.scenes)]]
        for label in names:
            if label not in worlds:worlds[label]=lat.load_world(label,a.ticks)
            measured,h=fit.measure(driver,worlds[label],params,a.workers,trace=True)
            h=h.astype('d')
            scores.append(merit(h,measured,label))
            blocks.append(probe(h[:,:2+2*d],d,ticks,radius,label=='flat'or label.startswith('seat')))
            for k,arr in [('min20ms',h[:,:,1].min(0)),('neg_ms',(h[:,:,1]<0.).sum(0)*20),
                         ('cost',scores[-1])]:measured[k]=arr
            save_rows+=lat.rows(measured,g,label)
        factor=1. if names[1].startswith('seat')else .61
        total=scores[0]+factor*scores[1]
        if not np.all(np.isfinite(total)):raise ValueError('unstable')
        winner=1+int(np.argmin(total[1:]))
        avg=[tuple(u+v*factor for u,v in zip(x,y))for x,y in zip(*blocks)]
        after=params[winner,indices].astype('d')
        optimal=solve(avg,regular,base/span,(base-after)/span)
        # Also try a partial step from the best measured point.
        for j in range(0,len(optimal),4):
            optimal[j]=optimal[j]-(base-after)/span*.65
        moves=np.stack(optimal)
        for j in dict.fromkeys(list(np.argsort(total[1:])[:4]+1)+list(np.argsort(scores[0][1:])[:3]+1)):
            bank.add(params[j],iteration=g,row=int(j),source=a.name)
        np.savez_compressed(dst/f'round-{g:03}.npz',key_values=params[:,indices],scores=scores)
        lat.csvwrite(dst/f'round-{g:03}.csv',save_rows)
        center=params[winner].copy();r=save_rows[winner]
        print(g,names[1],winner,round(total[winner],2),'flat',
              *(round(r[k],6)for k in ('mean','yaw','dx','min20ms','neg_ms','low5','min02','wave','gyro','dv','frrms')),
              'seconds',round(time.monotonic()-tic,1),flush=True)
    bank.store(dst.parent/(a.name+'.json'),plan=plan)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seed',type=int,default=85934);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--radius',type=float,default=.53);p.add_argument('--gens',type=int,default=19)
    p.add_argument('--ticks',type=int,default=162);p.add_argument('--knots',type=int,default=20)
    p.add_argument('--fields',nargs='+',choices=STEPS,default=['slide','heading','lean','load','roll','steer'])
    p.add_argument('--scenes',nargs='+',default=['seat4','seat0','seat8','tune.07_right_up',
        'seat0','screen.10_round','seat4','screen.05_right_up','seat8','replicate.06_right_up'])
    a=p.parse_args()
    if not 4<=a.knots<=ENTRY_KNOTS or a.ticks<152:raise ValueError(a)
    main(a)
