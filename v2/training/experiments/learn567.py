"""Fit a continuous lateral speed through late stance transfer.

The same causal controller is rolled out from independent standing and
seated starts. Penalize instantaneous spikes, 100 ms and 200 ms variation,
heading error, load and joint shock. Only spline coefficients are varied.
"""
from pathlib import Path
import argparse,time,numpy as np,torch
from . import lateral411 as lat,reshape463 as fit
from .learn499 import KEYS,CONFIG,save,sha,Pool,window,blocks,good,root
from .learn512 import suggest

SCALES=dict(glide=.00317,spin=.00221,tilt=.002071,steer=.031,drive=.042)
from .learn475 import STEPS
PRESS=dict(abduct=.00123,thigh=.00171,bend=.00181,rim=.0195)
def costs(h,standing,skip):
    group,base,stat=blocks(h,standing)
    y=h[:,:,1];x=h[:,:,0];yaw=h[:,:,2]
    n=len(y)
    body=np.cumsum(yaw,0)*.02
    pos=np.cumsum(x-(body-.01*yaw)*y,0)*.02
    v=y[skip:]
    f=np.diff(v,axis=0)
    norm=1./np.sqrt(len(v))
    minimum=v.min(0)
    below=good(.023-v)
    above=good(v-.079)
    effort=np.sqrt(h[:,:,12:28].mean(0))
    rel=good(effort-effort[0])
    def rise(d,z=0.):return good(d-d[0]-z)
    def high(v):return abs(v).max(0)
    prop=np.r_[np.zeros_like(v[:1]),np.cumsum(v,axis=0)]
    short=(prop[5:]-prop[:-5])*.2
    short10=(prop[10:]-prop[:-10])*.1
    thigh=root(np.sqrt(h[:,:,17]))
    knee=root(np.sqrt(h[:,:,18]))
    hub=root(np.sqrt(h[:,:,19]))
    m=abs(v.mean(0)-.05)
    accel=np.diff(f,axis=0)
    apex=v.max(0)
    spike=short.max(0)
    lag=np.cumsum(v-.05,axis=0)*.02
    lo=short10.min(0)
    hi=short10.max(0)
    group[0]=np.vstack([group[0],norm*(v-.05)/.0044,norm*f/.008,
        norm*accel/.019,norm*(short-.05)/.00485,norm*lag/.0028,
        norm*good(v-.081)/.00093,norm*good(short-.069)/.0011,
        good(.027-lo)/.0029,good(hi-.068)/.0023,
        good(apex-.091)/.0055,good(spike-.073)/.0045,
        norm*below/.00125,norm*good(.014-v)/.00065,norm*above/.00119,
        norm*good(.028-short)/.003,good(.011-minimum)/.0018,m/.0025,good(.026-short10.min(0))/.0032])
    group[1]=np.vstack([group[1],high(pos)/.0028,high(body)/.0098,
                      rise(high(pos))/.0013,rise(high(body))/.0031,norm*yaw[skip:]/.057])
    group[2]=np.vstack([group[2],norm*h[skip:,:,9]/.099,rise(root(h[:,:,9]))/.00214,
                  norm*h[skip:,:,6]/.073,norm*h[skip:,:,7]/.066])
    group[3]=np.vstack([group[3],rise(knee)/.012,rise(thigh)/.014,rise(hub)/.00092,
                 knee/.108,hub/.0075,rel.T/.029])
    progress=good(.012-minimum)*13754+good(.0045-minimum)*19433+root(v-.05)*9317
    progress+=root(below)*6299+root(above)*3081+good(.025-short.min(0))*2973
    progress+=root(f)*2836+good(.026-short10.min(0))*4148+m*5326
    steer=rise(high(pos))*5376+rise(high(body))*3512+high(pos)*4117+high(body)*2167
    ride=rise(root(h[:,:,9]))*9027+rise(root(h[:,:,6]))*4726+rise(root(h[:,:,7]))*4809
    heat=hub*3496+rise(hub)*11837+rise(knee)*728+rise(thigh)*486+rel.sum(1)*73
    # No candidate gets credit for overshooting and then stalling.
    quiet=good(apex-.086)*2766+good(spike-.071)*3881+good(hi-.066)*2822
    quiet+=high(lag)*4364+root(accel)*1034+root(short-.05)*4406
    quiet+=good(.031-lo)*4336+good(.025-short.min(0))*3214
    quiet+=good(.009-minimum)*12351
    score=progress+quiet+steer+ride*1.56+heat*1.82+base*.62
    return group,score,np.column_stack([stat,minimum,short.min(0),knee,hub,apex,spike,lo,hi])

@torch.no_grad()
def train(a):
    torch.set_num_threads(1);lat.context=fit.world
    tic=time.monotonic()
    rng=np.random.default_rng(a.seed)
    dest=Path('experiments/stage567')/a.name;dest.mkdir(exist_ok=False,parents=True)
    p=Pool(a.source);parent=ref=p.base
    table={f'lat_{k}_{j:02d}':SCALES[k] for k in a.fields for j in a.knots}
    if a.press:
        table.update({f'press_{k}_{j:02d}':v for k,v in PRESS.items() for j in range(15,28)})
    if a.foot:
        table.update({f'begin_{k}_{j:02d}':.62*v for k,v in STEPS.items() for j in range(17,23)})
    scales=np.array(list(table.values()))
    index=[KEYS.index(k)for k in table]
    d=len(index);n=2*d+38
    lo,hi=p.lo[index],p.hi[index]
    spec=dict(source=str(a.source),source_sha=sha(a.source),script=sha(Path(__file__)),
        control=sha(Path('s10/control.py')),knots=a.knots,table=table,seed=a.seed,
        radius=a.radius,skip=a.skip,ticks=a.ticks,gens=a.gens,scenes=a.scenes,n=n)
    save(dest/'plan.json',spec)
    print(a.name,d,n,flush=True)
    driver=lat.make_dynamic(n)
    starts=[lat.load_world(k,a.ticks)for k in a.scenes]
    moves=rng.normal(size=(36,d))*.032
    for g in range(a.gens):
        x=parent[index].astype('d')
        amp=a.radius*(1.-.59*g/a.gens)*[.72,1.15,.84,.53,1.21][g%5]
        perturb=amp*np.eye(d)
        q=np.repeat(parent[None],n,axis=0)
        q[0]=ref
        q[2:,index]=np.clip(x+scales*np.vstack((perturb,-perturb,moves)),lo,hi)
        obs=[];scores=[];measures=[]
        for label,start in zip(a.scenes,starts):
            h=window(driver,start,q,a.workers)
            parts,u,v=costs(h,label=='flat',a.skip)
            obs.append(parts);scores.append(u);measures.append(v)
        mats=[np.vstack(v)/np.sqrt(len(starts))for v in zip(*obs)]
        stats=np.stack(measures);values=np.stack(scores)
        loss=values-values[:,:1]
        worst=stats[:,:,11].min(0)
        cost=loss.mean(0)+loss.max(0)*.51+loss[0]*.48+good(.0065-worst)*13741
        cost+=good(stats[:,:,15].max(0)-.098)*1596+good(.029-stats[:,:,17].min(0))*5145
        cost+=np.sum(((q[:,index]-ref[index])/scales)**2,axis=1)*1.45
        if not np.isfinite(cost).all():raise ValueError(g)
        j=int(np.argmin(cost[1:])+1)
        moves=suggest(mats,amp,d,(x-ref[index])/scales,np.ones(d),(x-q[j,index])/scales)
        parent=q[j].copy()
        for r in dict.fromkeys([*np.argsort(cost[1:])[:4]+1,np.argmax(worst),np.argmin(stats[:,:,15].max(0))]):
            p.add(q[r],round=g,row=int(r))
        np.savez_compressed(dest/f'round-{g:03}.npz',cost=cost,stats=stats,columns=q[:,index],winner=j)
        print(g,j,round(cost[j],2),'min_y',stats[:,j,11].round(5).tolist(),
              'peak',stats[:,j,15].round(5).tolist(),'sec',round(time.monotonic()-tic,1),flush=True)
    p.store(dest.parent/(a.name+'.json'),plan=spec)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--press',action='store_true')
    p.add_argument('--foot',action='store_true')
    p.add_argument('--fields',nargs='+',choices=list(SCALES),default=list(SCALES))
    p.add_argument('--knots',nargs='+',type=int,default=list(range(11,20)))
    p.add_argument('--scenes',nargs='+',default=['flat','seat0','seat4','seat8'])
    p.add_argument('--radius',type=float,default=.154);p.add_argument('--seed',type=int,default=5770737)
    p.add_argument('--skip',type=int,default=61);p.add_argument('--ticks',type=int,default=169)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--gens',type=int,default=32)
    a=p.parse_args()
    if min(a.knots)<0 or max(a.knots)>19 or a.skip<1 or a.ticks-a.skip<51:raise ValueError(a)
    train(a)
