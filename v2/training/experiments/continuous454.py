"""Sweep sustained bias relief to minimize contiguous reverse travel."""
from . import even447 as prior,lateral411 as lat
from .sway451 import run
from .rates451 import parts,MODES
from .trial416 import scaled
import numpy as np

LOCAL=dict(relief_enter=.0048,relief_width=.0102,relief_roll=.145,relief_other=.154,
    relief_weight=.042,relief_diagonal=.025,relief_front=.0019,relief_rear=.0026,
    relief_right=.0013,relief_swing=.011,relief_step=.0065,relief_support=.0045,
    relief_clear=.0018,relief_spin=.0024,relief_rate=.053,relief_yaw=.215,
    relief_roll_rate=.006,relief_delay=.016)
DRIFT=dict(cruise_compress=.077,head_cubic=.034,side_roll_i=.046,
    side_roll_zero=.000045,side_roll_leak=.000064,side_gain=.00043,
    side_rate=.022,side_limit=.0021,cruise_rate=.0014,cruise_heading=.012)
lat.PRESETS.update(pivot=LOCAL,drift={**scaled(LOCAL,.85),**DRIFT},
    free={**scaled(LOCAL,.69),**scaled(prior.FLOW,.185),**scaled(prior.AUX,.47),**DRIFT})
def cost(d,mode):
    j={'walk':0,'heading':1,'ease':2,'soft':3,'step':4,'rate':5,'ride':6}.get(mode,0)
    loss=parts(d,1)@MODES[j]
    def high(k,v):return np.maximum(0.,d[k]-v)
    def low(k,v):return np.maximum(0.,v-d[k])
    loss+=low('half',.004)*2096+low('minimum',.016)*3065
    loss+=high('travel_back',9.)*3.41+high('yaw',.078)*928+high('dx',.029)*1021
    loss+=high('excess',.015)*331+high('max5',.039)*179+high('effort',d['effort'][1])*174
    if d['gyro'][0]<.128:
        loss+=high('yaw',.020)*2863+high('dx',.0058)*5684+high('gyro',.106)*2653
        loss+=high('max5',-.0006)*8451+high('excess',-.003)*8103
        loss+=high('dv',.1145)*4468+low('min02',.009)*7832+high('wave',.031)*3382
    return loss+1.e5*(1.-d['upright'])
if __name__=='__main__':
    lat.run=run
    lat.cost=cost
    lat.cli()
