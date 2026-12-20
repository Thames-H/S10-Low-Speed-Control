"""Reduce the periodic change of speed in leftward steps.

Treat the minimum progress through a half stride, lateral speed ripple,
measured side slip, motor heat proxies and observed rotation as separate
costs. All sensor and history processing stays in the deployable policy.
Extra velocity and force signals are used only by the training objective.
"""
import numpy as np
from . import step421 as prior, lateral411 as lat, trial416 as old
from .trial416 import scaled
from .probe412 import BALANCE,PERIODIC,FEEDBACK,EARLY
from .lateral411 import KEYS

# The concentrated second harmonic appears on every transfer of support.
PULSE={k:w*.38 for k,w in PERIODIC.items() if k.startswith(
    ('sway','twist','knee','balance','roll_speed','steer'))}
GEOMETRY={**old.FLOW,**prior.GEOMETRY,'freq':.014,'bias':.0018}
ELASTIC=dict(follow_wheel=.046,follow_rate=.019,x_center=.021,
             fr_h_speed=.019,fr_k_speed=.017,fr_h_delta=.014,fr_k_delta=.012,
             fr_h_force=.0024,fr_k_force=.0037,fr_pitch=.042,fr_memory=.031,
             fr_turn=.032,fr_roll=.018,fr_abd=.019,fr_abd_delta=.007,
             fr_loaded_pitch=.054,fr_loaded_roll=.04,fr_loaded_change=.021,
             fr_free_speed=.051,fr_free_slip=.064,fr_free_load=.017,
             fr_start_slip=.032,fr_start_thigh=.006,fr_start_pitch=.034,
             fr_start_knee=.022,fr_start_lean=.18,fr_start_free=.031,
             axle_front=.021,axle_speed=.018,axle_loaded=.049,axle_slip=.056,
             axle_unloaded=.083,axle_lean=.12,front_roll_d=.034,front_roll_e=.041)
ELASTIC={k:v for k,v in ELASTIC.items() if k in KEYS}
lat.PRESETS.update(
    ripple={**PULSE,**scaled(BALANCE,.29),**scaled(GEOMETRY,.42),
            **scaled(FEEDBACK,.22),**scaled(prior.CLEAR,.21),**scaled(ELASTIC,.25)},
    speed={**scaled(PULSE,.71),**scaled(BALANCE,.38),**scaled(GEOMETRY,.73),
            **scaled(FEEDBACK,.27),**scaled(prior.CLEAR,.44)},
    ease={**scaled(PULSE,.43),**scaled(BALANCE,.11),**scaled(FEEDBACK,.12),**scaled(ELASTIC,.91)},
    release={**scaled(prior.CLEAR,.7),**scaled(PULSE,.83),**scaled(GEOMETRY,.65),
             **scaled(FEEDBACK,.19),**scaled(ELASTIC,.22),**scaled(BALANCE,.27)},
    first={**scaled(EARLY,.31),**scaled(FEEDBACK,.26),**scaled(old.EARLY_TUNE,.61),
           **scaled(ELASTIC,.41)})
def run(driver,world,params,workers,cmd=.05,trace=False):
    d,h=prior.run(driver,world,params,workers,cmd,True)
    y=h[:,:,1].astype('d')
    g=np.vstack([np.zeros_like(y[:1]),np.cumsum(y,axis=0)])
    tail=min(150,len(y)//2)
    for n in (5,10,18):
        v=(g[n:]-g[:-n])/n
        d['low%d'%n]=v.min(0)
        d['rise%d'%n]=np.maximum(.01-v,0.).mean(0)
        d['ripple%d'%n]=v[tail:].std(0)
    d['retreat']=np.maximum(-y,0.).sum(0)*20. # mm
    d['late_back']=(y[tail:]<0.).mean(0)
    d['late_std']=y[tail:].std(0)
    d['step_jolt']=np.std(np.diff(y[tail:],axis=0),axis=0)
    d['swing_v']=np.abs(np.diff(y,axis=0)).max(0)
    d['frrms']=np.sqrt(h[:,:,19].astype('d').mean(0))
    d['frratio']=d['frrms']/np.maximum(1e-4,np.sqrt(world[2][:,19].astype('d').mean()))
    return (d,h)if trace else d

def score(d,mode='full'):
    def high(k,b=0.):return np.maximum(0.,d[k]-b)
    def low(k,b):return np.maximum(0.,b-d[k])
    def over(k):return high(k,d[k][0])
    def norm(k,target):return abs(d[k]-target)
    roll=(d['late_std']*2500+d['ripple5']*1250+d['ripple10']*980+
          d['ripple18']*1550+d['step_jolt']*1010+d['late_back']*93)
    roll+=d['retreat']*.67+d['rise5']*2180+low('low10',.011)*766+low('low5',0.)*230
    rate=norm('mean',.05)*6790+norm('steady',.05)*5520+norm('first',.05)*830
    rate+=d['gap']*265+low('minimum',.038)*770+high('maximum',.067)*470
    spin=d['yaw']*1060+d['yawrms']*814+d['dx']*1570+d['xrms']*1175+norm('yawend',0.)*202
    spin+=d['vxrms']*779+d['yawrsteady']*234+high('yaw',.027)*875+high('dx',.008)*821
    quiet=d['gyro']*250+over('gyro')*821+d['dv']*380+over('dv')*1533
    quiet+=d['vz']*214+over('peak')*9.8+over('force_sd')*3.1+d['slide']*6.4+d['slip']*.52
    quiet+=d['unload']*290+low('clear_min',2.8)*9.6+high('clear_max',12.)*2.6
    quiet+=high('duty_max',.735)*210+low('duty_min',.515)*98
    heat=over('total')*226+over('excess')*402+over('max5')*207+over('effort')*114
    heat+=high('excess',-.0015)*410+high('max5',-.0001)*261+high('frratio',.92)*91
    heat+=d['effort']*15+d['power']*4
    guard=1.e4*(1-d['upright'])+low('minimum',.009)*3800
    mix=dict(wave=(2.35,.75,.68,1.,.62),soft=(1.1,.87,.86,1.7,1.),
             ease=(.82,.83,1.,.9,1.84),heading=(.79,1.,1.73,.8,.78),
             enter=(.63,1.47,1.68,.82,1.))
    return guard+sum(a*b for a,b in zip(mix.get(mode,(1.,1.,1.,1.,1.)),(roll,rate,spin,quiet,heat)))

if __name__=='__main__':
    lat.run=run;lat.cost=score
    lat.cli()
