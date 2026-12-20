"""Tune the speed at support exchange and energy in the second harmonic.

Each parameter direction restarts the same model and motor history. Stack
the sensitivity of the observed Fourier modes across multiple starts.
Retain time-domain tracking, signed progress, peak drift, contact quality,
and per-motor load constraints. Each proposed step is evaluated in the
full closed loop at all starts before selection.
"""
from pathlib import Path
import argparse,time
import torch
import numpy as np
from . import learn496 as harmonic,learn476 as prior
from . import lateral411 as lat,reshape463 as scenarios
from .lateral411 import KEYS,CONFIG,read,sha,load_params,save
from .joint415 import Pool
from .learn476 import good,root
from .learn496 import amplitudes

def features(result,h,s,lean):
    z=h[s:].astype('d')
    y=z[:,:,1];err=y-.05
    x=z[:,:,0];w=z[:,:,2]
    q=len(y)**-.5
    fr=np.sqrt(z[:,:,19])
    gy=np.sqrt(z[:,:,6]**2+z[:,:,7]**2)
    mean=err.mean(0)
    freq=amplitudes(y)
    amps=np.hypot(freq[:8],freq[8:])
    dv=z[:,:,9]
    m=result
    # All references in this function refer to row zero rather than the
    # most recent winner. This precludes accumulating a gradual regression.
    def pos(k,d=0.):return good(m[k]-m[k][0]-d)
    def below(k,d=0.):return good(m[k][0]-m[k]-d)
    def rel(v,d=0.):return good(v-v[0]-d)
    def gap(v):return root(np.diff(v,axis=0))
    def pitch(r):return root(np.diff(r,axis=0))
    soft=good(2.23-m['clear_min'])
    extra=good(m['dv']-(.113 if lean else .1214))
    low=good(.024-y)
    up=good(y-.074)
    fx=amplitudes(x)
    fy=np.array([.71,1.35,.94,1.41,1.12,1.73,.83,1.28]*2)[:,None]
    df=gap(y)
    step=np.sqrt((np.diff(dv,axis=0)**2).mean(0))
    src=m['mean']-.05
    upper=m['dx']
    delta_v=pos('dv',.00023)
    delta_x=pos('dx',.00014)
    accel=pitch(gy)
    residuals=[
        np.vstack([q*err/.0062,freq*fy/.0039,mean/.00086,q*np.diff(y,axis=0)/.009,
          q*low/.00245,q*up/.0031,good(.022-y.min(0))/.00247,good(y.max(0)-.081)/.004,
          q*np.diff(y,n=2,axis=0)/.02,good(.038-m['minimum'])/.007]),
        np.vstack([q*x/.0083,q*w/.055,fx/.015,amplitudes(w)/.038,m['endx']/.0038,
          m['yawend']/.0081,m['dx']/.0043,m['yaw']/.014,delta_x/.0018,pos('yaw')/.0045,
          m['yawrms']/.0084,good(m['xrms']-.0024)/.0018]),
        np.vstack([q*dv/.093,q*gy/.069,q*np.diff(dv,axis=0)/.021,
            amplitudes(z[:,:,6])/.041,amplitudes(z[:,:,7])/.036,accel/.038,
            extra/.0026,delta_v/.00118,pos('gyro')/.0025,good(m['gyro']-.077)/.0051,
            pos('force_sd')/.44,soft/.136,below('clear_min',.053)/.17,
            pos('slide')/.169,pos('step_jolt')/.0029,rel(step)/.0036]),
        np.vstack([q*fr/.018,root(fr)/.013,rel(root(fr))/.0012,pos('power')/.21,
            pos('effort')/.0058,pos('frrms')/.0011,pos('max5')/.00067,
            q*np.sqrt(z[:,:,17])/.46,q*np.sqrt(z[:,:,16])/.83])
    ]
    speed=abs(mean)*12437+root(err)*12700+df*2286+root(low)*8127+root(up)*2611
    speed+=good(.021-y.min(0))*2797+good(y.max(0)-.081)*3014+good(.032-m['minimum'])*2415
    speed+=amps[1]*4188+amps[5]*6022+amps.sum(0)*1968+rel(df)*5021
    direction=m['dx']*3167+delta_x*5039+m['yaw']*874+pos('yaw')*3846
    direction+=m['yawrate']*616+pos('yawrate')*1378+m['vxrms']*1963+pos('xrms')*5377
    ride=m['dv']*2758+extra*9267+delta_v*16675+m['gyro']*3184+pos('gyro')*9438
    ride+=m['slide']*12.1+pos('slide')*39.3+pos('force_sd')*19.1+m['step_jolt']*1248
    ride+=soft*46+below('clear_min',.055)*87+good(2.025-m['clear_min'])*143
    ride+=rel(step)*1652+rel(accel)*1458+pos('step_jolt')*4849
    power=m['frrms']*4286+pos('frrms')*9776+pos('effort')*1867+pos('power')*41.4
    power+=pos('max5')*10014+pos('wheel_late')*6402+pos('excess')*2306
    score=np.array([speed,direction,ride,power])
    vals=np.stack([y.std(0),amps[1],amps[5],y.min(0),y.max(0),m['dx'],m['yaw'],
                 m['dv'],m['gyro'],m['clear_min'],m['slide'],m['effort'],m['max5'],m['frrms']],1)
    # Deliberately fit both the oscillation and its higher harmonics.
    # Penalise compensated roll that would improve v_y at the cost of tilt.
    # Measure long windows using the complete rollout, including entry.
    avg=np.vstack([np.zeros_like(y[:1]),np.cumsum(y,axis=0)])
    w10=(avg[10:]-avg[:-10])*.1
    short=good(.032-w10)
    A,B,C=amps[1],amps[3],amps[5]
    direction2=root(z[:,:,2])
    ydelta=root(np.diff(y,n=2,axis=0))
    residuals[0]=np.vstack([residuals[0],q*err/.0034,A/.00155,B/.0029,C/.0033,
         q*short/.0019,q*np.diff(y,axis=0)/.0068,mean/.00068,q*(w10-.05)/.0053])
    residuals[1]=np.vstack([residuals[1],q*w/.043,rel(direction2)/.0047,m['yawrms']/.0072])
    residuals[2]=np.vstack([residuals[2],q*z[:,:,6]/.044,
         good(m['dv']-m['dv'][0]-.0015)/.0021,good(m['gyro']-m['gyro'][0]-.001)/.0021])
    residuals[3]=np.vstack([residuals[3],q*fr/.0089,good(root(fr)-.0135)/.0022])
    score[0]+=A*14973+B*3641+C*2953+root(y-.05)*12936+root(short)*7189+ydelta*1433
    score[1]+=direction2*712+rel(direction2)*1198+m['dx']*660+m['yaw']*475
    score[2]+=good(m['dv']-m['dv'][0]-.0017)*9227+good(m['gyro']-m['gyro'][0]-.0013)*7276
    score[3]+=good(root(fr)-.0129)*8293+good(m['max5']-.0024)*5911
    violation=(1.-m['upright'])*1.e6+np.sum(h[:,:,1]<=0.,axis=0)*19+good(-h[:,:,1]).sum(0)*5184
    return residuals,score,violation,vals

def suggest(parts,amp,d,delta,scale,offset):
    raw=[]
    for block in parts:
        b=block[:,1]
        inc=block[:,2:d+2]
        dec=block[:,d+2:2*d+2]
        j=(inc-dec)*(.5/amp)
        curvature=((inc+dec)*.5-b[:,None])/amp
        raw.append((j.T@j,j.T@b,(curvature**2).sum(0)))
    items=[]
    for weights in [[1.,.46,.65,.43],[1.,1.,1.,1.],[1.,.76,1.32,2.15],
                   [1.3,.2,.21,.18],[1.,.61,2.44,.81],[1.,1.63,.86,.64]]:
        H,g,h=[sum(w*v[j]for w,v in zip(weights,raw))for j in range(3)]
        for prior,damp,cap,rate in ((.03,.61,.49,1.),(.009,.19,.95,.69),(.0018,.046,1.57,.55),
                  (.004,.018,1.44,.28),(.022,.13,.43,.22),(.141,.67,.18,.37)):
            reg=prior*scale
            du=np.linalg.solve(H+np.diag(reg+damp*h),-g-.26*reg*delta)
            step=du*min(rate,cap/(abs(du).max()+1.e-9))
            items.append(step+offset)
    return np.stack(items)

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);lat.context=scenarios.world
    rng=np.random.default_rng(a.seed)
    out=Path('experiments/stage536')/a.name
    out.mkdir(parents=True,exist_ok=False)
    pool=Pool(a.source)
    base=parent=pool.base
    harmonic.frequency=float(base[KEYS.index('freq')])
    table=harmonic.profile(a)
    if a.kind=='limited':
        table={k:v for k,v in table.items() if int(k[-1]) in [1,2,4,6] and (
              'slide'in k or 'turn'in k or 'together'in k or 'diagonal'in k or 'heave'in k or 'tilt'in k
              or 'twist'in k or 'pitch'in k or 'roll'in k or 'wide'in k)}
    if a.kind=='exchange':
        # Common, left/right, diagonal and fore/aft column pairs. Use
        # even orders for deflections in phase with both support switches.
        columns={'slide':(2,4,6),'turn':(1,2,4,6),'diagonal':(1,2,3,4),
          'spread':(1,2,4),'roll':(1,2,4,6),'heave':(2,4,6),'pitch':(1,2,4),
          'split':(1,2),'center':(2,4),'reach':(1,2,4),'height':(2,4),
          'together':(2,4),'tilt':(1,2),'fold':(1,3),'wide':(1,2),'twist':(1,2)}
        table={k:v for k,v in table.items() if int(k[-1]) in columns[k.split('_')[1]]}
    idx=[KEYS.index(k)for k in table]
    span=np.array(list(table.values()))
    d=len(idx);n=2+2*d+36
    penalty=np.array([.87+.089*int(k[-1])**2 for k in table])
    lo=pool.lo[idx];hi=pool.hi[idx]
    starts=a.groups
    plan=dict(source=str(a.source),sha=sha(a.source),profile=table,kind=a.kind,dim=d,population=n,
        frequency=harmonic.frequency,groups=a.groups,gens=a.gens,ticks=a.ticks,burn=a.burn,mode=a.mode,
        seed=a.seed,radius=a.radius,controller=sha(Path('s10/control.py')),script=sha(Path(__file__)))
    save(out/'plan.json',plan)
    print(a.name,d,n,a.groups,flush=True)
    driver=lat.make_dynamic(n)
    worlds={label:lat.load_world(label,a.ticks)for group in starts for label in group.split(',')}
    matrix=np.array([[1.,.87,.85,.83],[1.26,.94,1.23,1.1],[1.,1.06,1.26,1.4],
           [.91,1.72,.9,.85],[1.24,.84,.69,1.53],[1.09,.61,1.49,.69]])
    tic=time.monotonic()
    moves=rng.normal(size=(36,d))*.034
    for g in range(a.gens):
        labels=starts[g%len(starts)].split(',')
        amp=a.radius*(1.-.54*g/a.gens)*[.61,.86,1.28,.73,1.01][g%5]
        step=amp*np.eye(d)
        sample=np.repeat(parent[None],n,axis=0)
        center=parent[idx].astype('d')
        sample[0]=base
        sample[2:,idx]=np.clip(center+span*np.vstack([step,-step,moves]),lo,hi)
        norms=[];scores=[];fails=[];summary=[]
        for label in labels:
            m,h=scenarios.measure(driver,worlds[label],sample,a.workers,trace=True)
            r,s,f,z=features(m,h,a.burn,label=='flat')
            norms.append(r);scores.append(s);fails.append(f);summary.append(z)
        weights=matrix[a.mode if g%7 not in (3,6) else (2 if g%7==3 else 0)]
        values=np.stack(summary)
        score=np.einsum('tki,k->ti',np.stack(scores),weights)+np.stack(fails)
        z=score-score[:,:1]
        reg=(((sample[:,idx]-base[idx])/span)**2*penalty).sum(1)
        cost=z.mean(0)+.45*z.max(0)+.26*z[0]+.69*reg
        if not np.isfinite(cost).all():raise ValueError('bad proposal')
        best=int(np.argmin(cost[1:])+1)
        blocks=[np.vstack(m)/np.sqrt(len(m))for m in zip(*norms)]
        moves=suggest(blocks,amp,d,(center-base[idx])/span,penalty,(center-sample[best,idx])/span)
        parent=sample[best].copy()
        for j in dict.fromkeys([*np.argsort(cost[1:])[:4]+1,np.argmin(cost+values[:,:,0].mean(0)*17392)]):
            pool.add(sample[j],round=g,row=int(j))
        np.savez_compressed(out/f'round-{g:03}.npz',cost=cost,domains=score,measures=values,
                              key_values=sample[:,idx],choice=best)
        print(g,labels,best,round(cost[best],2),values[:,best].mean(0).round(5).tolist(),
             'sec',round(time.monotonic()-tic,1),flush=True)
    pool.store(out.parent/(a.name+'.json'),plan=plan)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--source',type=Path,required=True)
    p.add_argument('--groups',nargs='+',default=['flat,seat0,seat4','flat,seat8','seat0,seat8','flat,seat0,seat4,seat8'])
    p.add_argument('--mode',type=int,default=1,choices=range(6));p.add_argument('--seed',type=int,default=6543142)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--gens',type=int,default=39)
    p.add_argument('--kind',choices=['exchange','limited','sparse','lateral','focus','all'],default='exchange')
    p.add_argument('--radius',type=float,default=.154);p.add_argument('--modes',type=int,default=6)
    p.add_argument('--ticks',type=int,default=358);p.add_argument('--burn',type=int,default=165)
    a=p.parse_args()
    if not 1<=a.modes<=6 or a.burn<120 or a.ticks-a.burn<110:raise ValueError(a)
    main(a)
