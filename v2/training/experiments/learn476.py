"""Optimize steady gait by perturbing each harmonic under common contacts.

All columns run in the actual 50 Hz controller and 1 kHz plant. The same
linearization is used for several task priorities, including support,
wheel load, trunk motion and speed. We keep the parent until a measured
improvement and record both the selected and alternative Pareto points.
"""
from pathlib import Path
import time,argparse
import numpy as np
import torch
from . import lateral411 as lat, reshape463 as fit
from .lateral411 import KEYS,CONFIG,sha,save,load_params
from .joint415 import Pool
from s10.control import CADENCE_FIELDS,CADENCE_FREQ

def good(x):return np.maximum(x,0.)
def root(x):return np.sqrt(np.mean(x*x,axis=0))
def norm(h,s,m):
    # Express all velocities at the same sampling phase. Short impulse
    # changes at touchdown are kept as well as the periodic component.
    z=h[s:].astype('d')
    y=z[:,:,1]
    err=y-.05
    def long(q):return q.cumsum(0)*.02
    u=np.sqrt(1./len(y))
    gain=np.linspace(.6,1.4,len(y))[:,None]**.5*u
    trunk=gain*z[:,:,2]
    torque=np.sqrt(z[:,:,12:28].mean(0))
    dy=np.diff(y,axis=0)
    peak_speed=good(.022-y)+good(y-.08)
    w=np.ones(len(y));w[:10]=np.linspace(.18,1.,10)
    short=(err[2:]+err[1:-1]+err[:-2])/3.
    ys=np.vstack([err*gain/.014,short*u/.019,peak_speed*gain/.011,
        dy*u/.019,err.mean(0)/.0028,(m['mean']-.05)/.0035])
    yaw=long(z[:,:,2])
    move=long((z[:,:,0]+1j*y)*np.exp(1j*(yaw-z[:,:,2]*.01)))
    pos=np.vstack([trunk/.056,gain*z[:,:,0]/.012,
        gain*yaw/.009,gain*move.real/.007,m['endx']/.006,m['yawend']/.013,
        good(m['dx']-.006)/.006,good(m['yawlate']-.011)/.01])
    ride=np.vstack([z[:,:,6]*gain/.089,z[:,:,7]*gain/.085,
        z[:,:,47]*gain/.045,z[:,:,9]*gain/.16,
        good(m['dv']-.112)/.013,good(m['gyro']-.095)/.021,
        good(m['step_jolt']-.009)/.007,good(m['slide']-3.2)/2.,
        good(2.43-m['clear_min'])/.86, good(m['force_peak']-133)/40.])
    loads=np.vstack([torque[:,7]/.022,torque[:,5]/.61,
        good(m['max5']+.0015)/.013,good(m['excess']+.003)/.011,
        good(m['effort']-1.924)/.049,good(m['power']-8.)/2.9,z[:,:,10]*gain/8.])
    return [ys,pos,ride,loads]

def rating(h,m,tick,soft,mode):
    z=h[tick:].astype('d')
    x,y,w=z[:,:,0],z[:,:,1],z[:,:,2]
    def lo(k,v):return good(v-m[k])
    def hi(k,v):return good(m[k]-v)
    motion=root(y-.05)*3920.+y.std(0)*2360.+root(np.diff(y,axis=0))*1568
    motion+=good(.013-y.min(0))*807+good(y.max(0)-.09)*756+good(-y).sum(0)*19.
    motion+=abs(m['steady']-.05)*9311+abs(m['mean']-.05)*5287+lo('minimum',.034)*1944
    motion+=lo('low5',.004)*1760+lo('min02',.012)*2379+hi('travel_back',2.37)*6.
    pose=root(x)*1725+root(w)*474.+m['yawlate']*874+m['dx']*912+m['yawrms']*318
    pose+=hi('yawlate',.013)*2346+hi('yaw',.019)*2438+hi('dx',.0056)*3547
    ride=root(z[:,:,6])*274.+root(z[:,:,7])*250.+root(z[:,:,9])*530
    ride+=hi('gyro',.097)*2127+hi('dv',.113)*4810+hi('step_jolt',.01)*896
    ride+=lo('clear_min',2.21)*29.+lo('clear_min',1.87)*70.+hi('slide',3.67)*13.9
    power=m['wheel_late']*1421+hi('effort',1.923)*473.+hi('excess',-.003)*3195
    power+=hi('max5',-.001)*5271+hi('power',7.)*4.
    marker=[(1.,1.,1.,1.),(1.31,.73,.78,.73),(1.,.97,1.48,.87),(1.94,.62,.66,.51),
            (1.,1.29,1.13,1.61)][mode]
    score=sum(a*b for a,b in zip((motion,pose,ride,power),marker))
    return score+1.e5*(1.-m['upright'])+soft, motion+pose+ride+power

def estimate(blocks,amp,nd,base,penalty,offset):
    raw=[]
    for block in blocks:
        ref=block[:,1]
        p=block[:,2:nd+2];n=block[:,nd+2:2*nd+2]
        D=(p-n)*(.5/amp)
        e=((p+n)*.5-ref[:,None])/amp
        raw.append((D.T@D,D.T@ref,(e**2).sum(0)))
    moves=[]
    # The three most aggressive proposals are partly mixed with the
    # newly accepted point to reduce dependence on a contact switch.
    for scale in ([1.,.52,.65,.52],[1.,.93,.94,1.],
                  [1.05,.86,1.55,2.],[1.,.37,.27,.24],[1.,.85,.61,.32]):
        M,u,bias=[sum(g*b[j]for g,b in zip(scale,raw))for j in range(3)]
        for rho,damp,rate,cap,shrink in [(.024,.45,.92,1.,1.),(.004,.11,.84,1.68,1.),
                          (.00089,.013,.68,2.17,.82),(.081,.69,.66,.63,.45),
                          (.003,.008,.33,.55,.37)]:
            reg=rho*penalty
            k=np.linalg.solve(M+np.diag(reg+damp*bias),-u-.37*reg*base)
            step=k*min(rate,cap/(1.e-10+abs(k).max()))
            moves.append(step+offset*shrink)
    return np.stack(moves)

def profile(a):
    return {f'cadence_{f}_{m}':s for f,s in zip(CADENCE_FIELDS,[.0047,.0035,.0027,.0034,.0029,.0028])
            for m in CADENCE_FREQ if int(m[1])<=a.modes}

@torch.no_grad()
def train(a):
    torch.set_num_threads(1);lat.context=fit.world
    tic=time.monotonic()
    dst=Path('experiments/stage476')/a.name
    dst.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(a.seed)
    desc=profile(a)
    keys=list(desc);idx=[KEYS.index(k)for k in keys];span=np.array(list(desc.values()))
    d=len(keys);n=27+d*2
    ref=load_params(a.source)[1].numpy()
    parent=ref.copy()
    stock=load_params(lat.START)[1].numpy()
    penalty=np.array([(.87+.070*int(k[-1])**2 if k[-1].isdigit() else 1.32) for k in keys])
    lo,hi=np.array([CONFIG[k][:2]for k in keys]).T
    bank=Pool(a.source)
    plan=dict(name=a.name,keys=keys,span=span.tolist(),seed=a.seed,source=str(a.source),
       source_sha=sha(a.source),baseline=sha(lat.START),generations=a.gens,population=n,
       ticks=a.ticks,scenes=a.scenes,radius=a.radius,mode=a.mode,script=sha(Path(__file__)),
       controller=sha(Path('s10/control.py')))
    save(dst/'plan.json',plan)
    driver=lat.make_dynamic(n);worlds={}
    moves=rng.normal(size=(25,d))*.071
    for g in range(a.gens):
        label=a.scenes[g%len(a.scenes)]
        if label not in worlds:worlds[label]=lat.load_world(label,a.ticks)
        base=parent[idx].astype('d')
        radius=a.radius*(1.-.53*g/a.gens)*[.79,1.16,1.,.93][g%4]
        perturb=np.eye(d)*radius
        delta=np.vstack((perturb,-perturb,moves))
        params=np.repeat(parent[None],n,axis=0)
        params[0]=stock
        params[2:,idx]=np.clip(base+delta*span,lo,hi)
        m,h=fit.measure(driver,worlds[label],params,a.workers,trace=True)
        mode=a.mode if g+4<a.gens else 0
        reg=((params[:,idx]/span)**2*penalty).sum(1)*.52
        score,overall=rating(h,m,152,reg,mode)
        if not np.isfinite(score).all():raise ValueError('bad score')
        j=int(np.argmin(score[1:])+1)
        blocks=norm(h,152,m)
        moves=estimate(blocks,radius,d,base/span,penalty,(base-params[j,idx])/span)
        y=h[152:,:,1].astype('d')
        m.update(min_late=y.min(0),max_late=y.max(0),sigma=y.std(0),
                 dv_ss=root(h[152:,:,9]),vx_ss=root(h[152:,:,0]),loss=score,overall=overall)
        row=lat.rows(m,g,label)
        lat.csvwrite(dst/f'round-{g:03}.csv',row)
        np.savez_compressed(dst/f'round-{g:03}.npz',key_values=params[:,idx],scores=score)
        for x in dict.fromkeys(list(np.argsort(score[1:])[:3]+1)+list(np.argsort(overall[1:])[:3]+1)):
            bank.add(params[x],iteration=g,row=int(x),source=a.name)
        parent=params[j].copy()
        print(g,label,j,round(score[j],2),*(round(row[j][k],6)for k in (
              'mean','sigma','min_late','max_late','yaw','dx','gyro','dv','clear_min','slide','max5','effort')),
              'seconds',round(time.monotonic()-tic,1),flush=True)
    bank.store(dst.parent/(a.name+'.json'),plan=plan)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seed',type=int,default=6540);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--ticks',type=int,default=317);p.add_argument('--gens',type=int,default=39)
    p.add_argument('--modes',type=int,default=4);p.add_argument('--mode',type=int,default=1)
    p.add_argument('--scenes',nargs='+',default=['flat','flat','seat4','flat','seat0','flat','flat','seat8'])
    p.add_argument('--radius',type=float,default=.41)
    a=p.parse_args()
    if not 1<=a.modes<=4 or a.ticks<250:raise ValueError(a)
    train(a)
