"""Synthetic policy-input perturbations, independent of actuator limits.

These values probe sensitivity. They are not specifications of real S10
instruments. Apply only after a common nominal zero-command warmup. A
stale sample delays the sensor channels, never the operator's target or
the exact previous action. All units here precede SDK input scaling.
"""
from dataclasses import dataclass,asdict
import numpy as np


@dataclass(frozen=True)
class Probe:
    gyro_z_rad_s:float=0.
    roll_deg:float=0.
    pitch_deg:float=0.
    hip_rad:float=0.
    stale_period:int=0
    quantize:bool=False
    noise:float=0.


PROBES={
    'probe_gyro_left':Probe(gyro_z_rad_s=.0025),
    'probe_gyro_right':Probe(gyro_z_rad_s=-.0025),
    'probe_gyro_high':Probe(gyro_z_rad_s=.006),
    'probe_gyro_low':Probe(gyro_z_rad_s=-.006),
    'probe_roll_left':Probe(roll_deg=.4),
    'probe_roll_right':Probe(roll_deg=-.4),
    'probe_pitch_up':Probe(pitch_deg=.4),
    'probe_pitch_down':Probe(pitch_deg=-.4),
    'probe_hip_out':Probe(hip_rad=-.004),
    'probe_hip_in':Probe(hip_rad=.004),
    'probe_round':Probe(quantize=True),
    'probe_stale_10':Probe(stale_period=10),
    'probe_stale_4':Probe(stale_period=4),
    'probe_mix_a':Probe(.0025,.27,-.25,.0025,11,True,.6),
    'probe_mix_b':Probe(-.0025,-.27,.25,-.0025,11,True,.6),
}

# gyro = 0.005 rad/s, gravity = 0.001, leg encoder = 0.001 rad,
# motor speed = 0.01 rad/s. Wheel positions are hidden by the SDK.
STEP=np.array([.005*.25]*3+[.001]*3+[.001]*12+[.01*.05]*16,dtype='f')
CHANNELS=np.r_[0:6,9:21,25:41]


def metadata():
    return dict(start='after_common_warmup',parameters={k:asdict(v) for k,v in PROBES.items()},
                quantized_obs_indices=CHANNELS.tolist(),resolution_obs_units=STEP.tolist())


class Measured:
    def __init__(self,cfg):
        self.cfg=cfg
        r,p=np.deg2rad([cfg.roll_deg,cfg.pitch_deg])
        c,s=np.cos(r),np.sin(r)
        x=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        c,s=np.cos(p),np.sin(p)
        y=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
        self.rotation=(y@x).astype('f')
        self.last=None
        self.hips=np.array([1.,-1.,1.,-1.],dtype='f')*cfg.hip_rad

    def __call__(self,t,obs):
        row=obs.copy()
        cfg=self.cfg
        if cfg.pitch_deg or cfg.roll_deg:
            row[:,:3]=row[:,:3]@self.rotation.T
            row[:,3:6]=row[:,3:6]@self.rotation.T
        row[:,2]+=.25*cfg.gyro_z_rad_s
        row[:,9:21:3]+=self.hips
        if cfg.quantize:row[:,CHANNELS]=np.rint(row[:,CHANNELS]/STEP)*STEP
        if cfg.stale_period:
            fresh=row[:,CHANNELS].copy()
            if self.last is not None and (t+1)%cfg.stale_period==0:
                row[:,CHANNELS]=self.last
            self.last=fresh
        return row
