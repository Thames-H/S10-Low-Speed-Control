"""Refine continuity after liftoff with load on the front-right contact."""
from . import steady437 as last,lateral411 as lat
from .surge426 import run,GEOMETRY,ELASTIC,PULSE
from .trial416 import scaled,EARLY_TUNE
from .probe412 import BALANCE,EARLY,PERIODIC,FEEDBACK
from .step421 import CLEAR
import numpy as np

AUX=dict(hub_gain=.078,hub_limit=.0075,hub_tail=.11,carry_curve=.164,carry_pose=.12,
         side_roll_margin=.019,side_roll_i=.064,side_roll_zero=.000087,side_roll_leak=.000091)
FLOW={**scaled(last.TUNE,.41),**scaled(GEOMETRY,.26),**scaled(PULSE,.74),
       **scaled(ELASTIC,.39),**scaled(CLEAR,.51),**scaled(BALANCE,.33)}
lat.PRESETS.update(
    float={**FLOW,**AUX,**scaled(EARLY,.123),**scaled(EARLY_TUNE,.42)},
    skate={**scaled(FLOW,.62),**scaled(PERIODIC,.16),**scaled(ELASTIC,.51),**AUX},
    relief={**scaled(FLOW,.43),**scaled(ELASTIC,.81),**scaled(EARLY,.21),
          **scaled(EARLY_TUNE,.611),**scaled(AUX,1.25)},
    slope={**scaled(FLOW,.66),**scaled(last.old.SLOPE,.54),**scaled(last.LATE,.62),**AUX})

def score(d,mode):
    s=last.score(d,mode)
    def high(k,v):return np.maximum(0.,d[k]-v)
    def low(k,v):return np.maximum(0.,v-d[k])
    def around(k,v):return np.abs(d[k]-v)
    nominal=d['gyro'][0]<.128
    # The factory model usually stands still on this command. Combine
    # motor load relative to factory with absolute step-to-step costs.
    heat=high('effort',d['effort'][0])*344+high('max5',d['max5'][0])*838
    heat+=high('frratio',.89)*114+high('power',d['power'][0])*12
    stance=low('clear_min',2.1)*18+high('slide',14.1)*7
    walk=low('minimum',.026)*964+around('mean',.05)*8063+around('steady',.05)*5995
    spin=d['dx']*1502+high('dx',.029)*1542+high('yaw',.057)*981+high('yawlate',.029)*713
    if nominal:
        heat+=high('excess',-.003)*4050+high('max5',-.002)*3554
        heat+=high('effort',1.93)*348
        stance+=high('gyro',.104)*1944+high('dv',.114)*2941+d['step_jolt']*987
        walk+=low('min02',.012)*4867+low('low5',.003)*1086+d['retreat']*3.88
        walk+=d['late_std']*2816+d['late_back']*215+high('late_std',.030)*2179
        spin+=high('yaw',.019)*2398+high('yawlate',.012)*981+high('dx',.007)*2301
    else:
        walk+=low('minimum',.013)*3540+low('min02',-.028)*1143
        stance+=high('gyro',d['gyro'][0])*503+high('dv',d['dv'][0])*1616
    return .69*s+heat*(1.59 if mode=='ease'else 1.)+walk+spin+stance
if __name__=='__main__':
    lat.run=run
    lat.cost=score
    lat.cli()
