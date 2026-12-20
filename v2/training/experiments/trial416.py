"""Lateral covariance updates under alternating nominal and perturbed trials."""
from . import lateral411 as s
from .probe412 import EARLY,FEEDBACK,PERIODIC,BALANCE
import numpy as np

def scaled(d,r):
    return {k:w*r for k,w in d.items()}
EARLY_TUNE=dict(onset_level=.003, onset_pitch=.003,onset_lead=.004,
                onset_shift=.004,onset_front=.0036,onset_twist=.002,
                onset_freq=.013,onset_lag=.004,entry_height=.00019,entry_load=.006,
                intro_fl=.041,intro_hr=.053,plant_fr=.061,plant_hl=.064,
                depart_early=.05,depart_middle=.06,depart_end=.04,
                depart_rate=.018,depart_i_gap=.0008,depart_i_scale=.016,
                initial_phase=.005,rise=.009,head_fade=.044,
                head_early=.009,head_cubic=.08,head_damp=.04)
FLOW=dict(side_roll_zero=.00019,side_retain=.009,y_gain=.016,side_gain=.0015,
          side_leak=.00019,side_roll_margin=.017,trim_load=.019,trim_gain=.00061,
          trim_hip=.0016,trim_width=.0026,roll_k=.005,roll_d=.0025,round_step=.032,
          round_load=.028,round_lift=.025,lead=.0024,shift=.0017,shift_f=.0016,
          freq=.0105,lift=.00013,width=.011,swing=.007,angle_fl=.0022,angle_hr=.003,
          flex_fl=.031,flex_hr=.029,compliance_hr=.008,share_rear=.019)
s.PRESETS.update(
    ramp={**scaled(EARLY,.41),**scaled(FEEDBACK,.22),**EARLY_TUNE},
    stride={**scaled(PERIODIC,.26),**scaled(BALANCE,.28),**FLOW,**scaled(FEEDBACK,.16)},
    all={**scaled(PERIODIC,.19),**scaled(BALANCE,.22),**scaled(EARLY,.24),**scaled(FEEDBACK,.16),
         **scaled(EARLY_TUNE,.7),**scaled(FLOW,.71)},
    robust={**FLOW,**scaled(s.YAW,.42),**scaled(EARLY_TUNE,.5),**scaled(s.GAIT,.34),
            **scaled(FEEDBACK,.14),**scaled(PERIODIC,.105)})
old=s.cost
def score(stats,mode='full'):
    x=stats.__getitem__
    def high(k):return np.maximum(0.,x(k)-x(k)[0])
    def low(k,v):return np.maximum(0.,v-x(k))
    cost=old(stats,mode)
    turn=x('yaw')*489+x('yawrms')*345+x('dx')*794+abs(x('yawend'))*155
    push=abs(x('mean')-.05)*2880+low('minimum',.038)*547+low('min02',.002)*651
    push+=x('vyrms')*308+x('wave')*244+x('back')*53
    smooth=high('gyro')*457+high('dv')*871+x('gyro')*102+x('dv')*114
    pressure=high('max5')*214+high('excess')*385+high('effort')*66+high('total')*108
    pressure+=np.maximum(x('excess'),0.)*88+np.maximum(x('max5'),0.)*72
    return cost+turn+push+smooth+pressure

if __name__=='__main__':
    s.cost=score
    s.cli()
