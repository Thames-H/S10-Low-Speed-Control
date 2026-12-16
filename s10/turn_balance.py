"""Bounded support adjustment for a settled positive spin.

Use the gravity projection and the measured joint tracking errors. Neither
disturbance parameters nor contact measurements are available on this path.
All changes precede the existing effort limit and drift feedback.
"""
import torch
from torch import nn

# Range, neutral value. Hip and shank gains act on the estimated effort
# exceeding the threshold, in units of the nominal leg servo stiffness.
CONFIG={
    'rear_gain':(0.,.78,0.),
    'rear_limit':(.6,3.8,1.5),
    'rear_pair':(-.35,1.,.73),
    'rear_transfer':(-.6,.8,0.),
    'front_gain':(0.,.82,0.),
    'front_limit':(.4,2.4,1.16),
    'front_knee':(-.8,1.1,.14),
    'front_pair':(-1.,1.,0.),
    'release_fl':(0.,.54,0.),
    'rear_offset':(-.014,.014,0.),
    'front_offset':(-.015,.015,0.),
    'deadband':(.0008,.01,.0031),
    'slope_width':(.003,.03,.009),
    'cap':(.002,.019,.012),
    'damping':(0.,1.,.53),
}
NAMES=tuple(CONFIG)

def settings(values):
    if set(values)-set(CONFIG):raise ValueError('Unknown turn adjustment')
    data=[float(values.get(k,s[2])) for k,s in CONFIG.items()]
    if any(not lo-1.e-8<=x<=hi+1.e-8 for x,(lo,hi,_) in zip(data,CONFIG.values())):
        raise ValueError('Turn adjustment out of range')
    return data

class Balance(nn.Module):
    def forward(self,obs,q_des,meas,progress,params):
        from .control import smooth
        p=dict(zip(NAMES,params.split(1,dim=1)))
        v=obs[:,6:9]
        enable=smooth((v[:,2:3]-.02)/.02)*smooth((.11-v[:,2:3])/.042)
        enable=enable*smooth(1.-v[:,:2].abs().sum(1,True)/.024)*smooth((progress-.68)/.32)
        enable=enable*smooth((.054-obs[:,3:5].abs().sum(1,True))/.024)
        # The gravity projection indicates the direction of diagonal tilt.
        # Taper both terms near level rather than amplifying tiny errors.
        lean=obs[:,4:5]-obs[:,3:4]
        rear=enable*smooth((lean-p['deadband'])/p['slope_width'])
        front=enable*smooth((-lean-p['deadband'])/p['slope_width'])
        tau=80.*(q_des-meas)-40.*p['damping']*obs[:,25:37]
        hr=(-tau[:,9:10]-p['rear_limit']).clamp_min(0.)*p['rear_gain']/80.
        hr=rear*(hr+p['rear_offset'])
        fr=(-tau[:,4:5]-p['front_limit']).clamp_min(0.)*p['front_gain']/80.
        fr=front*(fr+p['front_offset'])
        fl=front*p['release_fl']*(tau[:,:1]-2.5).clamp_min(0.)/80.
        # Couple front and rear reactions on the same diagonal. Apply
        # the bounds in target space with the servo's original damping.
        z=hr*0.
        delta=torch.cat([-fl-p['rear_pair']*hr,p['front_pair']*fr,z,
                         z,fr,p['front_knee']*fr,
                         p['rear_transfer']*hr,z,z,hr,z,z],1)
        return q_des+torch.maximum(-p['cap'],torch.minimum(p['cap'],delta))
