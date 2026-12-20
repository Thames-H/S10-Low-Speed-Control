"""Search low-speed pivot feedback using LHS-seeded paired rollouts.

Uses development-only reset conditions and the standard SDK observation
contract. Optimize short-window yaw direction, center motion, leg and
motor load in matched trials. All correction limits stay in effect.
"""
import argparse, time, multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from . import steerB03 as env
from .steerB03 import P,KEYS,CONFIG,load_params,CFG,sha,save,read

GROUPS={
 'blend':dict(entry=.086,turn_start=.054,turn_range=.061,acquire_rate=.37,acquire_spin=.019,
              acquire_steer=.072,acquire_bias=.004,acquire_drive=.037,acquire_damp=.14,
              acquire_tilt=.19,acquire_roll=.21,acquire_lat=.0031,spin_fade=.35,spin_fade_at=.041),
 'contact':dict(turn_extend=.00135,turn_roll=.001,spin_corners=.15,spin_cap=.021,
              spin_threshold=.12,transfer_start=.08,transfer_width=.084,transfer_bias=.064),

 'observer':dict(observer_mix=.42,observer_lat=.12,observer_vx=.29,observer_yaw=.17,
              observer_mix_long=.33,observer_mix_near=.23,observer_bias_y=.00062,
              observer_bias_x=.0005,observer_on=.18,observer_shift=.006,
              observer_drift_bias=.00082,observer_limit=.012,observer_vx_damping=.24),
 'spin':dict(spin_drift=.47,spin_decay=.0016,spin_trim=.00092,spin_maximum=.036,
              spin_range=.0041,spin_load=.004,spin_lat=.003,spin_torso=.044,spin_drive=.68),
 'track':dict(w_gain=.114,w_wheel=.52,yaw_w=.78,yaw_d=.062,
              yaw_feedback=.149,yaw_integral=.055,yaw_forget=.095,wheel_mix=.68,
              yaw_pre=.112,yaw_servo=.13,drive_odom=.23,drive_p=.121),
 'load':dict(balance_rear_gain=.142,balance_rear_limit=.53,balance_rear_pair=.28,
             balance_rear_transfer=.23,balance_front_gain=.09,balance_release_fl=.094,
             balance_rear_offset=.0027,balance_front_offset=.002,balance_damping=.18,
             flex_hr=.14,flex_floor=.24,flex_speed=.15,flex_across=.16),
 'grade':dict(grade_min=.002,grade_span=.0025,grade_cross=.1,grade_center=.0026,
             grade_band=.0024,grade_late=.22,grade_turn_x=.15,grade_turn_y=.21,
             grade_vx=.12,grade_vy=.14),
 'gait':dict(height=.0019,lift=.00115,extend=.0004,hip=.0058,pitch=.006,bias=.0032,
             freq=.041,swing=.019,width=.024,lead=.0093,turn_lift=.00088,
             turn_sway=.0019,offset=.0034,load=.024),
 'hinge':dict(angle_hr=.008,angle_fr=.0054,angle_hl=.0054,angle_fl=.0054,
               spin_pitch=.059,spin_bias=.0045,spin_support=.012,
               spin_tuck=.0044,spin_release=.0085,spin_clearance=.00093),
 'damping':dict(lowpass_knee=.08,rate=.068,ratecap=.0036,drive_cap=.016,drive_slew=.026,
              transfer_hip=.042,transfer_wheel=.083,roll_k=.059,roll_d=.017,pivot_steer=.046),
}
from s10.control import RATE_FEATURES,RATE_CHANNELS
for channel in RATE_CHANNELS:
    GROUPS[channel]={'rotor_'+channel+'_'+name:v for name,v in zip(RATE_FEATURES,
            [.21,.28,.31,.32,.24,.41,.27,.18,.27,.27,.23,.23,.23,.23,.48,.16])}

def evaluate(batch,a):
    p,n,s,k=batch.shape
    film=batch.reshape(-1,1,s,k)
    q={k:v.reshape(p,n)for k,v in env.metrics(film).items()}
    speeds=batch[:,:,:,2]
    moving=env.forward(speeds,10)*1000.
    z=np.zeros_like(q['turn'])
    positive=lambda x:np.maximum(0.,x)
    # Longer records include several stance exchanges. Keep the best
    # initial response when changing gains used later in the pivot.
    slow=moving[:,:,94:].min(-1)
    start=moving[:,:,:90].min(-1)
    peak=1000.*q['turn']
    weak=1000.*q['weak']
    one=1000.*q['one']
    angle=(speeds-.05).cumsum(2)*.02
    q['wobble']=np.std(angle[:,:,94:],axis=2)
    q['early']=start
    q['moving']=slow
    q['lag2']=np.abs(angle[:,:,80:]).mean(2)
    post=1000.*np.mean(np.maximum(0.,.019-env.forward(speeds,10)),2)
    z+=a.center*(.31*peak+.19*1000.*q['end']+.33*positive(peak-31.))
    z+=a.center*(.66*positive(peak-peak[0]-3.)+.34*positive(1000.*(q['end']-q['end'][0])-4.))
    z+=2300.*abs(q['speed']-.05)+2000.*positive(abs(q['speed']-.05)-.003)
    z+=a.smooth*(.061*positive(16.-start)+.115*positive(10.-slow)+
            .15*positive(2.-weak)+.33*positive(12.-one)+.26*positive(30.-one)+
            3.45*post+1.64*positive(3.-weak).clip(max=4.)+930.*q['retreat'])
    z+=a.smooth*(323.*q['late']+268.*q['ripple']+390.*q['lag2']+345.*q['wobble'])
    z+=268.*q['gyro']+257.*q['dv']+152.*q['xy']+7.*q['rms']+4.*q['hr']+3.*q['fl']+27.*q['fr']
    for tag,margin,scale in [('gyro',.0012,550.),('dv',.001,630.),('ripple',.0008,840.),
            ('fr',.004,220.),('hr',.016,39.),('fl',.016,32.),('rms',.008,42.),
            ('xy',.0015,463.),('tilt',.004,112.),('peak',.12,2.8)]:
        z+=a.protect*scale*positive(q[tag]-q[tag][0]-margin)
    z+=8.*positive(16.-one)+.37*positive(4.-start)+.25*positive(-weak-50.)
    # Avoid a slow or reversing support exchange as the entry clock saturates.
    exit_gap=moving[:,:,92:164].min(2)
    cruise=moving[:,:,164:].min(2)
    trend=moving[:,:,95:]
    trough=np.minimum(exit_gap,cruise)
    z+=a.tails*(.44*positive(10.-exit_gap)+.53*positive(6.-cruise)+.49*positive(3.-weak)+
            .82*positive(5.-start)+2.85*positive(12.-trend).mean(2)+
            .058*positive(1.-trough)**1.38+1.26*positive(4.-trough).clip(max=5.))
    z+=a.tails*(.037*trend.std(2)+.078*positive(trend.max(2)-89.)+.39*positive(23.-one))
    deficits=positive(12.-trend)
    floor=np.sqrt(np.mean(deficits**2,2))
    z+=a.guard*(2.95*floor+3.7*positive(9.-cruise).clip(max=12.)+
        .54*positive(16.-exit_gap)+1.07*positive(14.-one)+
        900.*q['retreat']+83.*q['ripple']+2.55*positive(9.-weak).clip(max=11.))
    z+=a.heat*(220.*q['fr']+21.*q['hr']+19.*q['fl']+
        67.*q['rms']+380.*q['dv']+310.*q['gyro'])
    z+=1.e4*((q['tilt']>.36)|(q['height']<.29)|(one<=0.)|(q['peak']>22.))
    deficit=positive(5.-trend)
    z+=a.rounded*(.47*positive(6.-cruise)+1.8*np.sqrt(np.mean(deficit**2,2))
            +8.*np.mean(deficit,2)+.8*positive(1.-cruise).clip(max=6.)
            +1.08*positive(3.-cruise).clip(max=4.)+.11*positive(trend.max(2)-96.))
    merit=.57*z.mean(1)+.28*np.quantile(z,.83,axis=1)+.15*z.max(1)
    return merit,q

def loading(a):
    folder=P/'stagea78'/(a.source+'.json')
    data=read(folder)
    assert data['keys']==list(KEYS)[:len(data['keys'])]
    assert data['options'][0]['meta']['name']=='base'
    start=np.array(data['options'][a.row]['values'],'f')
    root=load_params(CFG)[2].numpy()
    np.testing.assert_array_equal(root[:len(start)],np.array(data['options'][0]['values'],'f'))
    assert len(start)==len(data['keys'])
    start=np.r_[start,root[len(start):]]
    return root,start,folder

def run(a):
    torch.set_num_threads(1)
    tic=time.monotonic()
    meta=env.calibrated()
    root,anchor,src=loading(a)
    features={};areas=[]
    for key in a.groups:
        group=GROUPS[key]
        for name in group:
            if name not in CONFIG:raise ValueError(name)
        areas.append(list(range(len(features),len(features)+len(group))))
        features.update(group)
    mask=np.array([KEYS.index(k)for k in features])
    scale=np.array(list(features.values()))
    lo,hi=np.array([CONFIG[k][:2]for k in features]).T
    assert len(mask)==sum(map(len,areas))
    def pack(values):
        p=np.tile(anchor,(len(values),1))
        p[:,mask]=np.clip(anchor[mask]+values*scale,lo,hi)
        return p
    out=P/'stageb03'/a.name;out.mkdir(exist_ok=False,parents=True)
    cases=env.suite.scenarios(12,a.seed+449)
    design={'stand':None,**{k:cases[k]for k in ['nominal','fixed4','fixed8','jitter']}}
    for k in ['mix_003','mix_007','mix_011']:design[k]=cases[k]
    for c in env.draw(a.seed+227,5,20):
        if c['block']==0 or c['label'].endswith('round'):design['stand_'+c['label']]=c
    save(out/'plan.json',dict(inputs=meta,settings=vars(a),start=sha(src),features=features,
            design=design,code=sha(Path(__file__)),simulator=sha(Path(env.__file__))))
    gen=np.random.default_rng(a.seed)
    mu=np.zeros(len(mask));best=mu.copy()
    sigma=1.;bestv=None;folds=[];archive=[];table=list(design)
    validate=['stand','nominal','fixed4','fixed8','mix_003','stand_00_round','stand_01_round','stand_00_downhill','stand_00_left_up','stand_00_leg_drag']
    bag=['stand','nominal','fixed4','fixed8','jitter']
    challenge=[k for k in table if k.endswith('round') or k.startswith('mix_')]
    varied=[n for n in table if n not in bag and n not in challenge]
    print('actors',len(mask),'validation',validate,'profiles',len(table),flush=True)
    with mp.get_context('fork').Pool(a.workers,initializer=env.init,initargs=(design,a.ticks))as pool:
        def fitness(candidates,labels,ticks):
            p=pack(candidates);seq=env.run(pool,np.vstack([root,p]),labels,ticks)
            merit,terms=evaluate(seq,a)
            return merit[1:]+.014*np.sum(candidates**2,axis=1),terms
        def summarize(q,j):
            return dict({k:float(z[j+1].mean())for k,z in q.items()},
               min1=float(q['one'][j+1].min()),pos=int((q['weak'][j+1]>0.).sum()),
               worst=float(q['turn'][j+1].max()))
        for i in range(a.gens):
            ids=areas[i%len(areas)]
            if i%3==2 or i>int(.58*a.gens):
                ids=sorted(gen.choice(len(mask),min(a.dims,len(mask)),replace=False))
            active=np.array(ids)
            variation=gen.normal(size=(a.pairs,len(active)))
            radius=a.radius*max(.18,1.-.85*i/a.gens)*sigma
            variation*=radius
            x=np.zeros((len(variation),len(mu)))
            x[:,active]=variation
            candidates=np.clip(np.vstack([mu,best,mu+x,mu-x]),-2.85,2.85)
            labels=[bag[i%len(bag)],gen.choice(varied),*gen.choice(challenge,2,replace=False)]
            horizon=min(a.ticks,[416,493,393,556,475,604][i%6])
            merit,_=fitness(candidates,labels,horizon)
            order=np.argsort(merit)
            top=order[:5]
            # A convex combination prevents high-variance jumps from a
            # single friction setting or a particularly favorable delay.
            mu=.77*np.average(candidates[top],weights=[7,4,3,2,1],axis=0)+.23*mu
            sample=candidates[top[0]]
            if i%a.interval==0 or i+1==a.gens:
                y=np.stack([best,mu,sample,candidates[top[1]]])
                full,perf=fitness(y,validate,a.ticks)
                j=int(np.argmin(full))
                if bestv is not None and abs(full[0]-bestv)>1.e-6:raise ValueError('reference changed')
                if bestv is None or j:
                    bestv=float(full[j]);best=y[j].copy()
                    m=summarize(perf,j)
                    archive.append(dict(gen=i,loss=bestv,values=pack(best[None])[0].tolist(),actual=m))
                    save(out/f'choice-{i:03d}.json',archive[-1])
                    sigma=min(1.16,sigma*1.074)
                else:sigma=max(.45,sigma*.87)
                if j==0 or full[1]>full[0]+4.:mu=.29*mu+.71*best
                q=archive[-1]['actual']
                print('generation',i,'accepted',len(archive),'loss',round(bestv,3),
                      'speed,center,peak,min1,hits,gyro,dv,hr',np.round([q[k]for k in
                      ('speed','turn','worst','min1','pos','gyro','dv','hr')],5),
                      round(time.monotonic()-tic,1),flush=True)
            folds.append(dict(gen=i,names=labels,rank=order.tolist(),merit=merit.tolist(),radius=radius,
                           active=active.tolist(),next=mu.tolist(),best=best.tolist()))
    save(out/'accepted.json',archive);save(out/'training.json',folds)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--source',default='a77a')
    p.add_argument('--groups',choices=list(GROUPS),nargs='+',default=list(GROUPS))
    for k,v in dict(row=19,ticks=478,workers=5,dims=17,pairs=10,gens=39,interval=2,seed=867151,
                    center=1.,smooth=1.,protect=.76,radius=.55,tails=1.,guard=.65,heat=.25).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--rounded',type=float,default=1.55)
    run(p.parse_args())
