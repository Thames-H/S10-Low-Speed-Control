"""Closed-loop fit of short yaw transfers against synthetic control delays.

No recordings of the evaluation policies are used as timing schedules. The
caller of timedB83 uses a stock warmup, reducing each measured interval to
an integer number of physics ticks and holding the last packet while busy.
"""
from pathlib import Path
import argparse, time, multiprocessing as mp
import numpy as np
import torch
from . import timedB83 as rig
from . import steerB03 as env
from .trainB80 import P, ROOT, KEYS, CONFIG, sha, read, save, CHANNELS, SOURCE
from .yawFitB59 import GROUPS
from s10.control import PIVOT_GRID, PIVOT_CHANNELS

def plans(seed,n):
    d={str(k):dict(extra=k,wall=[0]*n) for k in range(19)}
    rng=np.random.default_rng(seed+473)
    for i in range(50):
        mean=(7,9,11,12,13,14,15,16,10,14)[i%10]
        q=rng.normal(mean,1.4+.45*(i%3),n)
        q+=np.repeat(rng.normal(0,.9,size=(n+11)//12),12)[:n]
        # Include isolated missed releases and bursts, independently of
        # the archived scheduler. settings.wall describes simulated costs.
        q=np.rint(q).clip(1,20).astype(np.int64)
        if i%4==3:
            picks=rng.integers(8,n-6,size=2)
            q[picks]=rng.integers(22,36,size=2)
        d['v'+str(i)]=dict(extra=0,wall=rig.schedule(q*1000000,0).tolist())
    return d

def one(job):
    i,j,k,p,n=job
    d=rig.scenarios[k]
    return i,j,rig.runner.run(dict(extra=d['extra'],wall=d['wall'][:n]),p)

def records(pool,bank,labels,n):
    jobs=[(i,j,key,p,n) for j,key in enumerate(labels) for i,p in enumerate(bank)]
    h=np.empty((len(bank),len(labels),n,28),float)
    for i,j,z in pool.imap_unordered(one,jobs):h[i,j]=z
    if not np.isfinite(h).all():raise ValueError('invalid rollout')
    return h

def evaluate(h,labels,a):
    b,c,n,k=h.shape
    q={s:v.reshape(b,c)for s,v in env.metrics(h.reshape(-1,1,n,k)).items()}
    nominal=np.array([s in ('0','4','6','8')for s in labels])
    normal=np.array([s in ('0','4','6','8','9','10','11','12')for s in labels])
    x,y,w,d,yaw,m,leg,gyro=env.parts(h)
    w=w*1000
    z=env.forward(w,10);z1=env.forward(w,50)
    weak=z.min(2);one=z1.min(2)
    center=q['turn']*1000
    speed=q['speed']*1000
    dv=q['dv']*1000;g=q['gyro']*1000
    peak=leg.max(2)*1000
    rms=lambda v:np.sqrt(np.mean(v*v,axis=2))
    pos=lambda v:np.maximum(0.,v)
    up=lambda v,t=0.:pos(v-v[1]-t)
    tracking=(2.55*pos(12.-weak)+1.5*pos(3.-weak).clip(0.,15.)+
          4.8*pos(29.-one)+6.3*pos(14.-one)+7.*pos(1.-one)+
          5.4*rms(pos(14.-z))+.39*rms(z-50.)+.25*rms(w-50.)+
          2.*abs(speed-51.)+.12*pos(z.max(2)-94.)+1180*q['retreat'])
    tracking+=normal*(2.7*pos(10.-weak)+2.6*pos(32.-one)+.76*pos(z.max(2)-105.))
    tracking+=nominal*(7.*pos(10.-weak)+6.*pos(37.-one)+6.7*pos(3.-weak)+
                2.1*pos(abs(speed-51.)-8.))
    # Keep first movements in the correct direction as well.
    tracking+=2.9*pos(10.-z[:,:,:15].min(2))+1.9*pos(32.-z1[:,:,0])
    gait=(.36*dv+.22*g+.023*peak+.52*up(dv)+.58*up(g)+.03*up(peak,22)+
        2.1*np.rad2deg(q['tilt'])+.015*pos(-w.min(2)))
    gait+=nominal*(1.1*up(dv)+.92*up(g)+.055*up(peak))
    mot=rms(m)
    effort=14*q['rms']+11*q['hr']+51*q['fr']+34*up(q['rms'],.03)
    effort+=11*up(mot,.06).sum(2)+nominal*(21*up(mot,.039).sum(2)+31*up(q['hr']))
    effort+=11*pos(q['peak']-10.)+1.17*up(q['peak'],.3)
    location=.72*center+1.55*pos(center-30.)+nominal*(2.4*pos(center-26.)+1.4*up(center,1.))
    score=a.track*tracking+a.gait*gait+a.heat*effort+a.center*location
    score+=1.e4*((q['height']<.34)|(q['tilt']>.27)|(q['peak']>20.))
    # Worst-case risk and paired risk of losing the nominal response.
    rel=score-score[1]
    main=(.54*score.mean(1)+.18*np.quantile(score,.8,axis=1)+.12*score.max(1)
          +.12*score[:,nominal].mean(1)+.04*rel.max(1))
    q.update(tracking=tracking,gait=gait,effort=effort,location=location)
    return main,q

def describe(q,labels,i):
    fixed=np.array([s in ('0','4','6','8')for s in labels])
    row={s:float(v[i].mean())for s,v in q.items()}
    row.update(weakest=float(q['weak'][i].min()),min1=float(q['one'][i].min()),
        pos=int((q['weak'][i]>0).sum()),n=len(labels),n1=int((q['one'][i]>0).sum()),
        nominal_weak=float(q['weak'][i,fixed].min()),nominal_one=float(q['one'][i,fixed].min()),
        nominal_dv=float(q['dv'][i,fixed].mean()),nominal_center=float(q['turn'][i,fixed].max()),
        nominal_gyro=float(q['gyro'][i,fixed].mean()))
    return row

def space():
    sets={s:CHANNELS[s] for s in ('entry','landing','tracking','twist','wheel','spin','support')}
    sets.update(starts=dict(entry_steer=.63,entry_speed=.025,entry_span=.051,entry_fade=.073,
          entry_twist=.003,entry_stroke=.42,entry_load=.059,entry_diag=.041,entry_height=.001),
          touch=dict(turn_extend=.0006,spin_tuck=.0015,spin_pitch=.023,spin_support=.004,
          spin_release=.003,spin_clearance=.00041,lift=.00051,turn_lift=.00043,roll_k=.026))
    for s in ('steer','extension'):
        if s in GROUPS:sets[s]={k:v*.41 for k,v in GROUPS[s].items()}
    for s in PIVOT_CHANNELS:
        sets['k_'+s]={f'yaw_curve_{s}_{i:02d}':.18 if s not in ('steer','twist')else .27 for i in range(3,21)}
    return sets

def train(a):
    torch.set_num_threads(1)
    begin=time.monotonic()
    engines=env.calibrated()
    design=plans(a.seed,a.ticks)
    spec=read(SOURCE)
    assert list(KEYS)==spec['keys']
    refs=np.array([spec['options'][i]['values']for i in (0,38,14,12,40)],'f')
    space0=space()
    groups=a.groups or list(space0)
    names=[];sizes=[];parts={}
    for k in groups:
        t=space0[k];parts[k]=np.arange(len(names),len(names)+len(t))
        names.extend(t);sizes.extend(t.values())
    assert len(names)==len(set(names)) and set(names)<=set(CONFIG), (set(names)-set(CONFIG),[k for k in names if names.count(k)>1])
    ix=np.array([KEYS.index(k)for k in names]);low,high=np.array([CONFIG[k][:2]for k in names]).T
    valid=['0','4','8','9','10','11','12','13','14','15','16','18','v2','v4','v7','v9','v12','v15']
    first=['0','8','10','12','15','18','v4']
    rng=np.random.default_rng(a.seed)
    base=list(refs)
    edits=[('b63b',j)for j in (0,38,14,12,40)]
    for j in (1,2):
        for kv in [dict(rate=-.064),dict(rate=-.12,lowpass_knee=-.06),dict(acquire_rate=-.62),
             dict(yaw_w=-.56,yaw_d=-.035),dict(acquire_rate=-.5,yaw_w=-.42),
             dict(rate=-.082,acquire_rate=-.4),dict(roll_d=-.014,roll_k=-.032),
             dict(yaw_d=-.064),dict(w_gain=-.17,yaw_w=-.65),dict(drive_slew=-.045,drive_cap=-.006)]:
            v=refs[j].copy()
            for key,z in kv.items():
                i=KEYS.index(key);v[i]=np.clip(v[i]+z,*CONFIG[key][:2])
            edits.append((j,kv));base.append(v)
    src={}
    for ident in a.inputs:
        f=ROOT/ident.split(':')[0]/(ident.split(':')[1]+'.json')
        base.append(np.array(read(f)['values'],'f'))
        edits.append(ident);src[ident]=sha(f)
    base=np.array(base)
    destination=ROOT/a.name;destination.mkdir(exist_ok=False,parents=True)
    save(destination/'plan.json',dict(settings=vars(a),sources=src,engine=engines,source=sha(SOURCE),
       code=sha(Path(__file__)),runner=sha(Path(rig.__file__)),scheduler=sha(Path(rig.clock.__file__)),
       design=design,validation=valid,first=first,scales=sizes,features=names))
    updates=[];log=[]
    def report(it,tag,loss,row):
        print(it,tag,round(float(loss),2),row['pos'],row['n1'],row['n'],'ms',*np.round([
            row[k]*1000 for k in ('weakest','min1','nominal_weak','nominal_one','nominal_dv','nominal_gyro','nominal_center')],2),
             't',round(time.monotonic()-begin,1),flush=True)
    with mp.get_context('fork').Pool(a.workers,initializer=rig.init,initargs=(design,[]))as pool:
        def assess(pop,labels,n):
            return evaluate(records(pool,pop,labels,n),labels,a)
        rates,q=assess(base,first,min(159,a.ticks))
        initial=[]
        for j,cost in enumerate(rates):
            row=describe(q,first,j);report(j,'initial',cost,row)
            initial.append(dict(index=j,edit=edits[j],metrics=row,merit=float(cost),values=base[j].tolist()))
        save(destination/'initial.json',initial)
        chosen=int(np.argmin(rates[1:]))+1 if a.index<0 else a.index
        anchor=base[chosen]
        print('init',chosen,edits[chosen],flush=True)
        def pack(x):
            pop=np.tile(anchor,(len(x),1))
            pop[:,ix]=np.clip(anchor[ix]+x*sizes,low,high)
            return pop
        def noise(scale,styles):
            d=np.zeros((a.pairs,len(ix)))
            for i in range(a.pairs):
                for key in styles:
                    loc=parts[key]
                    if key.startswith('k_'):
                        mid=rng.uniform(3.,13.6);sig=rng.uniform(.8,3.)
                        z=np.arange(len(loc))
                        d[i,loc]=scale*np.exp(-.5*((z-mid)/sig)**2)*rng.normal()
                    else:
                        d[i,loc]=scale*rng.normal(size=len(loc))
            return d
        mu=np.zeros(len(ix));best=mu.copy();history=mu.copy();sigma=1.;last=None
        blocks=[b for b in [
             ['entry','tracking'],['landing','starts'],['k_twist','k_steer','k_steer_leg'],
             ['wheel','twist'],['k_support','k_open','k_cross','k_bend'],
             ['spin','support','touch'],['steer','extension'],['k_slide','k_roll','k_front','k_pitch','k_forward'],
             ['tracking','landing','wheel'],['entry','starts','k_steer','k_twist']]if all(g in groups for g in b)]
        if not blocks:blocks=[[k]for k in groups]
        for it in range(a.gens):
            styles=blocks[it%len(blocks)]
            if it%4==3:styles=rng.choice(groups,min(5,len(groups)),replace=False).tolist()
            scale=a.radius*sigma*(.37+.63*(1.-it/a.gens))*[.96,1.39,.6,.85,1.23][it%5]
            d=noise(scale,styles)
            if it:d[-1]=.62*history+.35*d[-1]
            pop=np.clip(np.vstack([best,mu,mu+d,mu-d]),-2.1,2.1)
            labels=[('0','4','8')[it%3],str(rng.integers(9,12)),str(rng.integers(12,15)),
                    str(rng.integers(15,19)),'v'+str(rng.integers(16,50))]
            if it%3==1:labels.append('8')
            n=min(a.ticks,[139,162,152,173][it%4])
            loss,v=assess(np.vstack([refs[:2],pack(pop)]),labels,n)
            rank=np.argsort(loss[2:]+np.mean(pop**2,axis=1),kind='stable')
            trial=pop[rank[0]];elite=np.average(pop[rank[:4]],axis=0,weights=[6,3,2,1])
            history=.46*history+.54*(elite-mu)
            mu=.23*mu+.77*elite
            if it%a.interval==0 or it==a.gens-1:
                z=np.array([best,mu,trial])
                rates,terms=assess(np.vstack([refs[:2],pack(z)]),valid,a.ticks)
                if last is not None:np.testing.assert_allclose(rates[2],last,atol=1.e-6,rtol=0.)
                if not it:
                    for j in (0,1):report(it,'baseline'+str(j),rates[j],describe(terms,valid,j))
                for j,t in enumerate(pack(z)):
                    updates.append(dict(gen=it,kind=j,metrics=describe(terms,valid,j+2),merit=float(rates[j+2]),values=t.tolist()))
                idx=int(np.argmin(rates[2:]))
                last=float(rates[2+idx])
                best=z[idx].copy()
                mu=best*.63+mu*.37
                sigma=min(1.21,sigma*1.057)if idx else max(.54,sigma*.93)
                save(destination/f'choice-{it:03d}.json',updates[-3+idx])
                report(it,'updated' if idx else 'retained',last,updates[-3+idx]['metrics'])
            log.append(dict(gen=it,styles=styles,scale=scale,sigma=sigma,n=n,labels=labels,loss=loss.tolist(),
                  rank=rank.tolist(),mu=mu.tolist(),best=best.tolist()))
    save(destination/'training.json',log)
    save(destination/'proposals.json',updates)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--groups',nargs='+',choices=list(space()))
    p.add_argument('--inputs',nargs='+',default=[])
    for k,v in dict(seed=3493997,ticks=199,workers=7,pairs=5,gens=64,interval=4,
             radius=.52,index=-1,track=1.,gait=.84,heat=.93,center=.89).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
