"""Refine lateral entry, steering, transient wheel load and sustained cadence.

Reproduce by starting from an exported parameter file. At each update
the optimizer sees all proposals in two matched trials, one nominal
and one from the development schedule, with the same observation noise.
"""
from . import continuous454 as family, lateral411 as lat
from .continuous454 import scaled,parts,MODES
from .sway451 import run as prior
from s10.control import BRIDGE_GROUPS
import numpy as np

HAND={**{'bridge_'+k:.142 for k in BRIDGE_GROUPS},'bridge_end':.067,'bridge_span':.087}
PAIR=dict(soft_late=.106,soft_joint=.121,soft_wheel=.127,soft_clip=.15,
        hub_gain=.078,hub_limit=.008,hub_tail=.105,carry_pose=.135,carry_curve=.113)
CHASSIS=family.prior
PULSE=CHASSIS.PULSE
TUNE=CHASSIS.FLOW
lat.PRESETS.update(
 mixed={**scaled(TUNE,.228),**scaled(family.LOCAL,.395),**scaled(family.DRIFT,.54),
      **scaled(CHASSIS.AUX,.38),**scaled(PAIR,.78),**scaled(HAND,.83)},
 transfer={**scaled(TUNE,.112),**scaled(CHASSIS.EARLY_TUNE,.164),
           **scaled(CHASSIS.ELASTIC,.49),**PAIR,**HAND},
 cadence={**scaled(TUNE,.31),**scaled(PULSE,.63),**scaled(family.DRIFT,.52),
           **scaled(CHASSIS.PERIODIC,.093),**scaled(PAIR,.73),**scaled(HAND,.53)},
 contour={**scaled(TUNE,.117),**scaled(family.DRIFT,.851),
      **scaled(family.LOCAL,.52),**scaled(CHASSIS.AUX,.58),**scaled(PAIR,.34),**scaled(HAND,.5)})
FILE=lat.P/'stage463/tune.json'
_standard=lat.context
def world(name):
    if name.startswith('tune.'):
        label=name.split('.')[1]
        [row]=[q for q in lat.read(FILE)['trials'] if q['label']==label]
        return lat.Starts([lat.Domain(**row['domain'])],settle=row['settle']),int(row['seed'])
    return _standard(name)

def measure(driver,world,params,workers,cmd=.05,trace=False):
    d,h=prior(driver,world,params,workers,cmd,True)
    q=h.astype('d')
    y=q[:,:,1]
    err=np.r_[np.zeros_like(y[:1]),np.cumsum(y-cmd,axis=0)]
    d['min06']=((err[3:]-err[:-3])/3.+cmd).min(0)
    d['midstart']=abs(err[:131]).max(0)*.02
    d['slowwave']=np.sqrt(np.mean((err[10:]-err[:-10])**2,axis=0))*.1
    d['wheel_first']=np.sqrt(q[:130,:,19].mean(0))
    d['wheel_late']=np.sqrt(q[130:,:,19].mean(0))
    d['leg_early']=np.sqrt((q[:130,:,9]**2).mean(0))
    d['gyro_start']=np.sqrt((q[:130,:,6:8]**2).sum(2).mean(0))
    # Mark the nominal world using the domain parameters and applied
    # observation noise. A cached world must not rely on a global label.
    init,noise,ref=world
    d['plain']=np.full(len(params),float(np.max(abs(noise))==0. and init.domains[0]==lat.Domain()))
    d['quiet']=np.full(len(params),float(np.max(abs(noise))==0.))
    return (d,h)if trace else d

def score(d,mode):
    i={'motion':0,'heading':1,'torque':2,'ride':3,'keep':4,'speed':5,'slip':6}.get(mode,0)
    base=parts(d,1)@MODES[i]
    def high(k,a):return np.maximum(0.,d[k]-a)
    def low(k,a):return np.maximum(0.,a-d[k])
    def over(k):return high(k,d[k][1])
    pose=high('yaw',.046)*1036+high('dx',.027)*1021+over('yawlate')*490
    walk=low('half',.011)*2255+low('minimum',.019)*2659+high('travel_back',5.5)*3.
    walk+=over('midstart')*867+over('late_back')*164+over('late_std')*2121+over('slowwave')*1902
    ride=over('gyro')*1183+over('dv')*1939+over('yawrate')*256+over('slide')*6.5+over('step_jolt')*983
    power=over('effort')*251+over('max5')*345+over('frrms')*1174+over('hubwarm')*916+over('power')*10
    if d['quiet'][0]:
        power+=d['wheel_first']*2154+d['wheel_late']*1843+high('hubwarm',-.0015)*3925
        power+=high('max5',-.0014)*2508+high('excess',-.0008)*2021
        ride+=over('leg_early')*2204+over('gyro_start')*973+high('slide',3.53)*9.3
        walk+=d['late_std']*3634+d['late_back']*235+d['retreat']*1.31+high('late_std',.026)*4399
        walk+=low('min02',.010)*2823+low('low5',.0)*1468+abs(d['steady']-.05)*8711
        pose+=high('yaw',.019)*2825+high('yawlate',.014)*1446+high('dx',.0065)*3106
    if d['plain'][0]:
        power+=high('max5',-.0011)*7781+high('excess',-.0035)*5411+high('effort',1.927)*429
        walk+=abs(d['mean']-.05)*7454+low('min02',.0125)*3464+low('low5',.0)*1291
        ride+=high('dv',.113)*5419+high('gyro',.098)*2678
        pose+=high('yaw',.017)*4813+high('dx',.0045)*4737
    v=.66*base+pose*(1.52 if i==1 else 1.)+power*(1.7 if i==2 else 1.)
    v+=walk*(1.5 if i in (4,5) else 1.)+ride*(1.47 if i==3 else 1.)
    return v+1.e5*(1.-d['upright'])
if __name__=='__main__':
    lat.cost=score
    lat.context=world
    lat.run=measure
    lat.cli()
