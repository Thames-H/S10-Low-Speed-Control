"""Fit positive yaw in closed loop with matched motion and actuator costs.

The archived SDK reset conditions are development data. An independent
validation block must be generated only after a complete policy is frozen.
"""
import argparse, time, os, csv, multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from . import steerB03 as env
from .yawFitB59 import GROUPS
from .steerB03 import P, KEYS, CONFIG, CFG, sha, read, save, load_params

ROOT=P/'stageb80'
SOURCE=P/'stageb63/b63b.json'
ANCHORS=(0,38,14,12,40)
FIXED=['nominal','fixed4','fixed8']
CHANNELS={
    'landing': dict(lowpass_knee=.052,rate=.042,ratecap=.0022,drive_slew=.018,drive_cap=.009,
                    transfer_hip=.027,transfer_wheel=.046,pivot_steer=.021,roll_d=.0085),
    'step': dict(lift=.00073,turn_lift=.00051,spin_clearance=.00055,turn_extend=.00068,
                 spin_tuck=.0022,spin_release=.004,spin_pitch=.024,spin_support=.006,
                 angle_hr=.0045,angle_hl=.0033,angle_fl=.0033,angle_fr=.0033),
    'stance': dict(height=.0013,pitch=.0034,freq=.023,swing=.013,width=.012,hip=.0035,
                   lead=.0063,offset=.0029,load=.016,turn_sway=.0015,bias=.0016,extend=.00028),
    'support': {k:v*.52 for k,v in GROUPS['load'].items()},
    'tracking': {k:v*.56 for k,v in GROUPS['track'].items()},
    'spin': {k:v*.46 for k,v in GROUPS['spin'].items()},
    'entry': {k:v*.49 for k,v in GROUPS['blend'].items()},
}
for key in ['twist','wheel']:
    CHANNELS[key]={k:v*.42 for k,v in GROUPS[key].items()}

def prepare(seed):
    cases=env.suite.scenarios(12,seed+449)
    design={'stand':None,**{k:cases[k]for k in FIXED+['jitter','mix_003','mix_007','mix_011']}}
    for c in env.draw(seed+227,5,20):
        if c['block']==0 or c['label'].endswith('round'):
            design['stand_'+c['label']]=c
    return design

def simulate(job):
    i,j,label,p,ticks=job
    return i,j,env.simulate(label,p,ticks)

def records(pool,bank,labels,n):
    jobs=[(i,j,label,p,n) for j,label in enumerate(labels) for i,p in enumerate(bank)]
    h=np.empty((len(bank),len(labels),n,28),float)
    for i,j,row in pool.imap_unordered(simulate,jobs):h[i,j]=row
    if not np.isfinite(h).all():raise ValueError('invalid state')
    return h

def evaluate(h,labels,a):
    p,c,n,k=h.shape
    q={key:v.reshape(p,c)for key,v in env.metrics(h.reshape(-1,1,n,k)).items()}
    x,y,w,path,yaw,motor,leg,gyro=env.parts(h)
    take=106
    rms=lambda z:np.sqrt((z*z).mean(2))
    late=rms(leg[:,:,take:])*1000
    shake=rms(gyro[:,:,take:])*1000
    s=1000*w
    m=env.forward(s,10);w1=env.forward(s,50)
    post=m[:,:,take:]
    weak=m.min(2);one=w1.min(2);slow=post.min(2)
    nominal=np.asarray([name in FIXED for name in labels])
    early=leg[:,:,:take]
    peak=leg.max(2)*1000
    tail=np.quantile(leg[:,:,take:],.973,axis=2)*1000
    peak_tilt=np.rad2deg(q['tilt'])
    tilt=np.rad2deg(rms(np.hypot(h[:,:,:,4],h[:,:,:,5])))
    q.update(leg_late=late,gyro_late=shake,leg_peak=peak,leg_tail=tail,angle=tilt)
    pos=lambda z:np.maximum(z,0.)
    def up(v,threshold=0.,ref=0):
        return pos(v-v[ref]-threshold)
    # The first two actors in every block are sa69af and sb75af. Penalize
    # changes separately in fixed SDK conditions and contact perturbations.
    dv=q['dv']*1000; g=q['gyro']*1000
    gait=(.85*late+.63*shake+.28*dv+.21*g+.016*peak+.046*tail+
          .095*rms(early)*1000+6.1*tilt+1.15*peak_tilt)
    gait+=1.35*up(late)+1.04*up(shake)+.55*up(dv)+.17*up(g)+.017*up(peak,16)+.067*up(tail,3)
    gait+=.43*up(late,0.,1)+.45*up(shake,0.,1)
    gait+=nominal*(.9*up(late,-.4)+.65*up(shake,-.35)+.6*up(dv,-.2)+.061*up(tail))
    center=1000*q['turn']
    bias=1000*np.sqrt(np.mean(abs(path[:,:,take:])**2,axis=2))
    err=(s-50.).cumsum(2)*.02
    limits=pos(9.-post)
    soft=(.68*pos(8.-weak)+.45*pos(12.-slow)+2.4*pos(-weak).clip(max=16)+
          1.7*np.sqrt(np.mean(limits**2,axis=2))+2.2*pos(22.-one)+
          .21*pos(29.-one)+2.1*pos(4.-weak).clip(max=8.)+.075*pos(post.max(2)-92))
    soft+=nominal*(1.6*pos(11.-weak)+1.35*pos(37.-one)+1.4*pos(17.-slow)+2.8*pos(1.-weak))
    soft+=1.04*pos(np.minimum(weak[1],15)-weak-3.7)+.97*pos(np.minimum(one[1],39)-one-4.2)
    soft+=1.03*abs(q['speed']*1000-50)+.093*np.mean(abs(err[:,:,95:]),axis=2)
    soft+=.26*q['ripple']*1000+.16*post.std(axis=2)+1150*q['retreat']
    location=(.22*center+.15*bias+.32*up(center,4,1)+.28*up(bias,2,1)+
        nominal*(.84*pos(center-29.)+.45*pos(bias-20.)))
    local=rms(motor)
    effort=24*q['hr']+114*q['fr']+31*q['rms']+8*q['fl']
    effort+=98*up(q['hr'],.012,1)+92*up(q['hr'],.011)+84*up(q['rms'],.008,1)+175*up(q['fr'],.0015,1)
    effort+=17*pos(local-local[1]-.041).sum(2)+23*pos(local-local[0]-.06).sum(2)
    score=a.gait*gait+a.direction*soft+a.center*location+a.heat*effort
    score+=1e4*((q['tilt']>.32)|(q['height']<.34)|(q['one']<=0.)|(q['peak']>19.))
    relative=score-score[1]
    merit=.54*relative.mean(1)+.18*np.quantile(relative,.78,axis=1)+.11*relative.max(1)
    merit+=.17*(relative[:,nominal] if nominal.any() else relative).mean(1)
    q.update(gait=gait,tracking=soft,effort=effort,center_loss=location)
    return merit,q

def describe(labels,q,j):
    fixed=np.array([s in FIXED for s in labels])
    row={k:float(t[j].mean())for k,t in q.items()}
    row.update(weakest=float(q['weak'][j].min()),min1=float(q['one'][j].min()),
               pos=int(np.sum(q['weak'][j]>0)),n=len(labels))
    if fixed.any():
        row.update(nominal_weak=float(q['weak'][j,fixed].min()),nominal_dv=float(q['dv'][j,fixed].mean()),
           nominal_gyro=float(q['gyro'][j,fixed].mean()),nominal_center=float(q['turn'][j,fixed].max()))
    return row

def train(a):
    torch.set_num_threads(1)
    beg=time.monotonic()
    engines=env.calibrated();spec=read(SOURCE)
    if not spec['keys']==list(KEYS):raise ValueError('parameter order')
    refs=np.array([spec['options'][i]['values']for i in ANCHORS],'f')
    np.testing.assert_array_equal(refs[0],load_params(CFG)[2].numpy())
    dest=ROOT/a.name
    dest.mkdir(exist_ok=False,parents=True)
    design=prepare(a.seed)
    groups=list(a.groups)
    names=[];sizes=[];parts=[]
    for g in groups:
        items=CHANNELS[g];parts.append(np.arange(len(names),len(names)+len(items)))
        names+=list(items);sizes+=list(items.values())
    assert len(set(names))==len(names) and all(n in CONFIG for n in names)
    ix=np.array([KEYS.index(n)for n in names]);low,high=np.array([CONFIG[n][:2]for n in names]).T
    valid=FIXED+['stand','jitter','stand_00_round','stand_01_round','stand_00_downhill',
               'stand_00_left_up','stand_00_leg_drag','mix_007']
    assert set(valid).issubset(design)
    extra=[z for z in design if z not in valid]
    save(dest/'plan.json',dict(anchors=ANCHORS,source=sha(SOURCE),engine=engines,script=sha(Path(__file__)),
         simulator=sha(Path(env.__file__)),settings=vars(a),design=design,validation=valid,features=names,scales=sizes))
    rng=np.random.default_rng(a.seed)
    def step(anchor,t):
        q=np.tile(anchor,(len(t),1))
        q[:,ix]=np.clip(anchor[ix]+t*sizes,low,high)
        return q
    def print_stats(i,l,tag,row):
        print(i,tag,round(float(l),3),'weak,min1,nom200,late_dv,late_gyro,center,hr,rms',*np.round([
            row['weakest']*1000,row['min1']*1000,row['nominal_weak']*1000,row['leg_late'],
            row['gyro_late'],row['nominal_center']*1000,row['hr'],row['rms']],4),round(time.monotonic()-beg,1),flush=True)
    def suggest():
        trial=list(refs)
        ids=[('anchor',i)for i in ANCHORS]
        edits=[{'freq':-.007,'rate':-.006},{'lowpass_knee':.014,'rate':-.009},
               {'lift':-.00017,'turn_lift':-.00012},{'ratecap':-.00053,'rate':-.011},
               {'spin_clearance':-.000046,'spin_release':.00091},{'spin_tuck':-.00046,'spin_pitch':.0063},
               {'turn_lift':-.00019,'width':-.0016},{'height':-.00051,'hip':.00068}]
        for j in [1,2]:
            for obj in edits:
                x=refs[j].copy()
                for k,v in obj.items():x[KEYS.index(k)]=np.clip(x[KEYS.index(k)]+v,*CONFIG[k][:2])
                ids.append((ANCHORS[j],obj));trial.append(x)
        for i,j,v in [(1,2,.45),(1,2,.72),(1,2,.87),(1,3,.48),(2,3,.19),(2,4,.07)]:
            trial.append((refs[i]*(1.-v)+refs[j]*v).astype('f'))
            ids.append(('cross',[ANCHORS[i],ANCHORS[j],v]))
        return np.array(trial),ids
    trainlog=[];updates=[]
    with mp.get_context('fork').Pool(a.workers,initializer=env.init,initargs=(design,a.ticks))as pool:
        def assess(pop,labels,n):
            return evaluate(records(pool,pop,labels,n),labels,a)
        candidates,ids=suggest()
        first=FIXED+['stand','stand_00_round']
        if a.seed_bank is not None:
            reference=read(ROOT/a.seed_bank/'initial.json')
            assert read(ROOT/a.seed_bank/'plan.json')['source']==sha(SOURCE)
            seed_index=a.index
            np.testing.assert_array_equal(candidates[seed_index],np.array(reference[seed_index]['values'],'f'))
        else:
            cost,terms=assess(candidates,first,min(a.ticks,500))
            rows=[]
            for i in range(len(ids)):
                row=describe(first,terms,i)
                print_stats(i,cost[i],'initial',row)
                rows.append(dict(index=i,edit=ids[i],values=candidates[i].tolist(),merit=float(cost[i]),metrics=row))
            save(dest/'initial.json',rows)
            seed_index=int(np.argmin(cost[1:]))+1 if a.index<0 else a.index
        if not a.gens:return
        anchor=candidates[seed_index]
        best=np.zeros(len(ix));mu=best.copy();bestloss=None
        sigma=1.
        history=np.zeros_like(best)
        for it in range(a.gens):
            block=parts[it%len(parts)]
            if it%3==2 or it>=a.gens//2:
                block=np.sort(rng.choice(len(ix),min(17,len(ix)),replace=False))
            rad=a.radius*(.32+.68*(1.-it/a.gens))*sigma
            d=np.zeros((a.pairs,len(ix)))
            d[:,block]=rng.normal(size=(a.pairs,len(block)))*rad
            if it:
                d[-1]=.63*history+.4*d[-1]
            points=np.clip(np.vstack([best,mu,mu+d,mu-d]),-1.75,1.75)
            labels=[FIXED[it%3],valid[3+it%(len(valid)-3)],rng.choice(extra)]
            if it%2:labels.append(FIXED[(it+1)%3])
            n=min(a.ticks,[445,511,398,545,491][it%5])
            rates,q=assess(np.vstack([refs[:2],step(anchor,points)]),labels,n)
            merit=rates[2:]+.4*np.mean(points**2,axis=1)
            order=np.argsort(merit,kind='stable')
            trial=points[order[0]]
            new=np.average(points[order[:4]],weights=[6,4,2,1],axis=0)
            history=.54*history+.46*(new-mu)
            mu=.21*mu+.79*new
            if it%a.interval==0 or it==a.gens-1:
                z=np.stack([best,mu,trial])
                rates,v=assess(np.vstack([refs[:2],step(anchor,z)]),valid,a.ticks)
                if bestloss is not None:np.testing.assert_allclose(rates[2],bestloss,atol=1.e-7,rtol=0.)
                if not it:
                    for j in (0,1):print_stats(it,rates[j],'baseline'+str(ANCHORS[j]),describe(valid,v,j))
                idx=int(np.argmin(rates[2:]))
                for j,t in enumerate(z):
                    row=describe(valid,v,j+2)
                    updates.append(dict(gen=it,kind=j,merit=float(rates[j+2]),metrics=row,values=step(anchor,t[None])[0].tolist()))
                bestloss=float(rates[idx+2])
                best=z[idx].copy()
                if idx:
                    sigma=min(1.18,sigma*1.036)
                else:sigma=max(.55,sigma*.93)
                mu=.62*best+.38*mu
                save(dest/f'choice-{it:03d}.json',updates[-3+idx])
                print_stats(it,bestloss,'updated' if idx else 'retained',updates[-3+idx]['metrics'])
            trainlog.append(dict(gen=it,labels=labels,n=n,ix=block.tolist(),rank=order.tolist(),
                 merit=merit.tolist(),best=best.tolist(),mu=mu.tolist(),sigma=sigma,radius=rad))
    save(dest/'training.json',trainlog)
    save(dest/'proposals.json',updates)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--groups',nargs='+',default=list(CHANNELS),choices=sorted(CHANNELS))
    p.add_argument('--seed-bank')
    for k,v in dict(seed=8761553,workers=4,ticks=600,gens=30,pairs=5,interval=3,
                    index=-1,radius=.316,gait=1.16,direction=1.04,center=1.02,heat=.88).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
