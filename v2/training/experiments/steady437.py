"""Post-transition lateral motion under matched delays and side slopes."""
from . import slant431 as old, lateral411 as lat
from .surge426 import PULSE,GEOMETRY,ELASTIC,run
from .trial416 import scaled, EARLY_TUNE
from .probe412 import BALANCE,PERIODIC,FEEDBACK,EARLY
from .step421 import CLEAR
import numpy as np
LATE=dict(cruise_heading=.046,cruise_rate=.004,cruise_damping=.012,cruise_roll=.006,
          cruise_start=.075,cruise_span=.054,cruise_compress=.14,
          cruise_turn=.152,cruise_stroke=.035)
TUNE={**scaled(old.BASE,.73),**scaled(old.SLOPE,.47),**LATE}
lat.PRESETS.update(
    phase={**TUNE,**scaled(EARLY,.16),**scaled(EARLY_TUNE,.51)},
    trim={**scaled(TUNE,.58),**scaled(EARLY,.17),**scaled(ELASTIC,.49),**scaled(CLEAR,.31)},
    stable={**TUNE,**scaled(old.SLOPE,.78),**scaled(GEOMETRY,.31)},
    smooth={**scaled(LATE,.57),**scaled(old.SLOPE,.26),**scaled(PULSE,.88),**scaled(ELASTIC,.36),
            **scaled(CLEAR,.42),**scaled(GEOMETRY,.47),**scaled(BALANCE,.27)})
def score(d,mode):
    # Late yaw excursions can be larger than the opening peak. Couple
    # the lateral ripple and per-actuator constraints to the matched start.
    def excess(k,v):return np.maximum(0.,d[k]-v)
    def minimum(k,v):return np.maximum(0.,v-d[k])
    s=old.score(d,mode)
    yaw=d['yawlate']*796+d['yawrsteady']*251+excess('yawlate',.033)*964+d['xrms']*1129
    soft=excess('wave',.035)*1213+excess('gyro',d['gyro'][0])*615+excess('dv',d['dv'][0])*711
    slide=excess('slide',d['slide'][0])*21+minimum('clear_min',2.1)*9.2
    heat=excess('effort',d['effort'][0])*168+excess('max5',d['max5'][0])*126
    if d['gyro'][0]<.128:
        heat+=excess('excess',-.001)*1325+excess('max5',.001)*514
        soft+=d['late_std']*1387+d['late_back']*99+minimum('low5',-.009)*835
        yaw+=excess('yaw',.019)*1040
    return s+yaw+soft+slide+heat
if __name__=='__main__':
    lat.run=run
    lat.cost=score
    lat.cli()
