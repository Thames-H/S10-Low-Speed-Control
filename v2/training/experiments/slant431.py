"""Paired derivative-free training over sloped, compliant and delayed contacts."""
from . import surge426 as prev, lateral411 as lat
from .surge426 import PULSE,GEOMETRY,ELASTIC
from .trial416 import scaled, EARLY_TUNE
from .probe412 import BALANCE,PERIODIC,FEEDBACK,EARLY
from .step421 import CLEAR
import numpy as np

SLOPE=dict(grade_cross=.22,grade_center=.0018,grade_band=.0014,grade_late=.13,
       bank_shift=.24,bank_force=.7,bank_roll=.23,bank_push=.13,bank_dwell=.12,
       bank_front=.16,bank_lift=.015,side_retain=.007,side_leak=.0002,
       side_roll_margin=.023,side_roll_i=.092,side_roll_zero=.00017,
       side_gain=.0012,side_roll_leak=.00022,side_speed_limit=.0037,
       side_rate=.046,side_limit=.0053,side_lift=.00047,side_support=.018,
       side_relax=.042,side_reduce=.092,side_peak=.047,side_roll_cap=.038,
       head_cubic=.085,head_damp=.043,loop=.0038)
BASE={**scaled(BALANCE,.22),**scaled(GEOMETRY,.3),**scaled(PULSE,.46),
        **scaled(ELASTIC,.31),**scaled(CLEAR,.34),**scaled(FEEDBACK,.18)}
lat.PRESETS.update(
    hills={**BASE,**SLOPE},
    crosswind={**scaled(BASE,.72),**scaled(SLOPE,1.32),**scaled(EARLY_TUNE,.3)},
    plume={**scaled(BASE,1.09),**scaled(SLOPE,.58),**scaled(EARLY,.13),
       **scaled(EARLY_TUNE,.34)},
    start={**scaled(BASE,.44),**scaled(EARLY,.22),**scaled(EARLY_TUNE,.5),
           **scaled(lat.OPEN,.15),**scaled(FEEDBACK,.19)})
def score(d,mode='full'):
    s=prev.score(d,mode)
    def high(k,t):return np.maximum(0.,d[k]-t)
    def low(k,t):return np.maximum(0.,t-d[k])
    def bad(k):return high(k,d[k][0])
    dr=d['yaw']*403+np.abs(d['yawend'])*186+d['dx']*739+d['vxrms']*518
    dr+=bad('yaw')*581+bad('dx')*1800+bad('gyro')*687+bad('dv')*1208
    dr+=d['wave']*981+bad('wave')*1997+bad('slide')*13+bad('duty_max')*264
    dr+=high('duty_max',.85)*464+low('clear_min',1.5)*12+bad('force_peak')*.31
    heat=bad('total')*188+bad('effort')*91+bad('peak')*6.7+bad('max5')*162
    tr=low('minimum',.025)*1520+low('min02',.003)*1081+abs(d['mean']-.05)*2136
    tr+=d['rise5']*3801+bad('back')*81
    # Extra floor for the noiseless release and post-stand delay sweep.
    if d['gyro'][0]<.128:
        tr+=low('min02',.006)*2640+low('low5',-.006)*690+d['retreat']*2.45
        tr+=d['yaw']*551+d['gyro']*311+d['rmse02']*97
        heat+=high('excess',-.0008)*660+high('max5',0.)*186
    return s+dr+heat+tr

if __name__=='__main__':
    lat.run=prev.run
    lat.cost=score
    lat.cli()
