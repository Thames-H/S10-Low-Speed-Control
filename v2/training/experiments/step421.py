"""Fit lateral tire clearance while constraining slip, landing and effort."""
from . import trial416 as base, wheel419
from . import lateral411 as lat
from .lateral411 import START,KEYS,CONFIG,load_params,save,sha
from .trial416 import scaled
from pathlib import Path
import argparse,time
import numpy as np
import torch

OUT=Path('experiments/stage421')

CLEAR=dict(clear_fl=.0020,clear_fr=.0011,clear_hl=.0024,clear_hr=.0013,
           clear_time_fl=.016,clear_time_hl=.018,clear_time_fr=.011,clear_time_hr=.012,
           clear_span=.030,clear_prepare=.18,clear_stance=.0036,clear_force=.032,
           clear_roll=.038,clear_transfer=.011,clear_press=.00051)
GEOMETRY=dict(flex_hl=.052,flex_fl=.061,lift=.00042,lift_early=.16,
        lift_soft=.06,front_symmetry=.055,release_floor=.14,
        release_force=.084,release_phase=.018,release_width=.021,release_side=.088,
        share_rear=.029,lowpass_knee=.022,front_swing=.022,
        shift=.0031,shift_f=.0036,swing=.011,load=.012,
        roll_k=.013,roll_d=.0039,extend=.00058,lead=.0031,shape=.094,
        height=.00014,bias=.0017,hip=.0039,round_load=.031,
        support_round=.04,overlap=.016,width=.017)
GEOMETRY={k:v for k,v in GEOMETRY.items() if k in CONFIG}
lat.PRESETS.update(
  foot={**CLEAR,**GEOMETRY,**scaled(base.BALANCE,.26),**scaled(base.FEEDBACK,.13)},
  fluid={**scaled(base.PERIODIC,.28),**scaled(base.BALANCE,.24),**scaled(base.FLOW,.66),
         **scaled(CLEAR,.49),**scaled(GEOMETRY,.43),**scaled(base.FEEDBACK,.17)},
  lift={**CLEAR,**scaled(base.BALANCE,.21)},
  cross={**scaled(CLEAR,.49),**scaled(base.PERIODIC,.23),**scaled(base.EARLY,.18),
         **scaled(base.BALANCE,.27),**scaled(base.FLOW,.62),**scaled(base.FEEDBACK,.14)})

def run(driver,world,params,workers,cmd=.05,trace=False):
    start,noise,stock=world
    n=len(params);steps=len(noise)
    batch=start.batch([0]*n,workers)
    tires=wheel419.monitor(batch,steps)
    shift=np.repeat(noise[:,None],n,axis=1)
    y=torch.tensor([[0.,cmd,0.]]).repeat(n,1)
    h=driver.rollout(batch,y,torch.as_tensor(params,dtype=torch.float32),steps,input_noise=shift)
    if isinstance(h,torch.Tensor):h=h.numpy()
    info=lat.metrics(h,stock,cmd)
    info.update(wheel419.summarize(tires))
    return (info,h) if trace else info

def score(d,mode='full'):
    a=base.score(d,mode)
    def high(key):return np.maximum(0.,d[key]-d[key][0])
    def gap(key,low):return np.maximum(0.,low-d[key])
    clear=gap('clear_min',6.)*10.5+gap('clear_min',3.)*5.6
    clear+=np.maximum(0.,d['clear_max']-12.)*3.1
    clear+=np.maximum(0.,d['duty_max']-.745)*122+gap('duty_min',.52)*86
    slip=d['slide']*3.+d['slip']*.6+high('slide')*4.1+high('slip')*.32
    impact=high('force_peak')*.48+high('force_sd')*5.4
    impact+=d['unload']*160.+high('dv')*945.+high('gyro')*350+high('peak')*7.1
    coef={'clear':1.8,'load':.6,'slide':1.1,'soft':.65}.get(mode,1.)
    return a+clear*coef+slip*(2.1 if mode=='slide' else 1.)+impact

def create(src,n,seed,name):
    rng=np.random.default_rng(seed)
    ref=load_params(START)[1].numpy()
    start=load_params(src)[1].numpy()
    opts=[]
    def add(raw,**changes):
        x=raw.copy()
        for k,v in changes.items():
            a,b=CONFIG[k][:2]
            x[KEYS.index(k)]=np.clip(v,a,b)
        opts.append(dict(axis=1,slot=len(opts),values=x.tolist(),meta=changes))
    add(ref);add(start)
    for h in (.001,.003,.006,.009,.012,.015):
        for c in ('fl','hl','fr','hr','pair','stance'):
            for t in ((-.064,-.038,-.015,0.,.012,.048) if c in ('pair','stance')else (0.,)):
                if c in ('pair','stance'):
                    add(start,clear_fl=h,clear_hl=h,clear_time_fl=t,clear_time_hl=t,
                        clear_prepare=.5 if c=='stance'else .0,clear_span=.504 if c=='stance'else .412)
                else:add(start,**{'clear_'+c:h})
    while len(opts)<n:
        u=rng.uniform
        add(start,clear_fl=u(.001,.012),clear_hl=u(.001,.014),
            clear_fr=u(-.002,.003),clear_hr=u(-.0025,.001),clear_time_fl=u(-.085,.046),
            clear_time_hl=u(-.085,.046),clear_span=u(.32,.53),
            clear_prepare=u(.0,.9),clear_force=u(-.045,.065),clear_stance=u(-.009,.009),
            clear_press=u(-.001,.00095))
    save(OUT/(name+'.json'),dict(keys=KEYS,source=sha(src),options=opts,seed=seed))
    print(name,len(opts),flush=True)

if __name__=='__main__':
    import sys
    if sys.argv[1]=='bank':
        ap=argparse.ArgumentParser()
        ap.add_argument('--source',type=Path,default=Path('experiments/r415a.json'))
        ap.add_argument('--size',type=int,default=224)
        ap.add_argument('--seed',type=int,default=173313)
        ap.add_argument('--name',default='probe')
        a=ap.parse_args(sys.argv[2:])
        create(a.source,a.size,a.seed,a.name)
    elif sys.argv[1]=='eval':
        import runpy
        # The development evaluator imports these functions by name.
        lat.run=run;lat.cost=score
        sys.argv=sys.argv[1:]
        runpy.run_module('experiments.eval414',run_name='__main__')
    else:
        lat.run=run;lat.cost=score
        lat.cli()
