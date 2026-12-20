"""Refine a settled yaw controller in fixed SDK and noisy contact rollouts.

This experiment is separate from the frozen sd00af validation. Pair new
rollouts only with development controls. Selection uses no held-out runs.
"""
import argparse,hashlib,json,multiprocessing as mp,time
from pathlib import Path
import numpy as np
import torch
from s10.control import KEYS, CONFIG
from . import timedB83 as rig
from . import steerB03 as env
from .trainB84 import plans
from .wheelB98 import records
from .leanC83 import training_model, SOURCE as XML
import baseline as base
P=Path('experiments')
NET=P/'stagec69'/'c69a'
SOURCE=P/'stageb82/b82ah.json'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def save(f,d):
    with f.open('x')as g:json.dump(d,g,allow_nan=False)
class MatchingTimed:
    """Use the SDK's matching stationary history for every fixed delay.
    Only the warm-up varies. Variable schedules begin with the 4 ms hold.
    """
    def __init__(self):
        self.runners={}
    def run(self,settings,p,keep=False):
        extra=settings['extra']
        d=extra if extra in (0,4,8) and not np.any(settings['wall']) else 4
        if d not in self.runners:
            packet=rig.suite.scenarios(0,899071)[{0:'nominal',4:'fixed4',8:'fixed8'}[d]]
            runner=object.__new__(rig.Timed)
            runner.model=rig.TurnPackets(packet,.05,600)
            self.runners[d]=runner
        return self.runners[d].run(settings,p,keep=keep)
def initialize(design,worlds):
    base.load_model=training_model
    rig.scenarios=design
    rig.link.initialize(NET,{})
    rig.runner=MatchingTimed()
    env.sims={k:env.world(c,1000)for k,c in worlds.items()}
def reference(h,labels):
    for i,t in enumerate(('sb75af','sd00af')):
        for j,key in enumerate(labels):
            if key not in ('0','4','8'):continue
            f=P/'stage302/extended'/(t+'-60-'+key)/'physical_yaw-candidate.npz'
            n=h.shape[2]
            with np.load(f,allow_pickle=False)as d:
                p=d['poses'][:n+1]
                u=d['torque'][:n]
                yaw=(50.*np.diff(p[:,3])).astype('f')
                e=(u**2).mean(1).astype('f')
                np.testing.assert_array_equal(h[i,j,:,2],yaw)
                np.testing.assert_allclose(h[i,j,:,12:28],e,rtol=4.e-7,atol=5.e-8)
def assess(h,labels):
    """Keep both comparator rows and all axes in the same motor order."""
    assert np.isfinite(h).all()and h.ndim==4 and h.shape[3]==28
    b,c,n,_=h.shape
    yaw=1.e3*h[:,:,:,2];wave=yaw[:,:,113:]
    cut=env.forward(yaw,10);wide=env.forward(yaw,50)
    one=wide.min(2);mini=cut.min(2);mid=cut[:,:,99:].min(2)
    core=wide[:,:,100:]
    rms=lambda z:np.sqrt(np.mean(z**2,axis=2))
    pos=lambda z:np.maximum(0.,z)
    std=wave.std(2);mean=yaw.mean(2)
    fast=rms(np.diff(wave,axis=2))
    slow=rms(cut[:,:,105:]-50.)
    wobble=rms(core-50.)
    tilt=np.hypot(h[:,:,:,4],h[:,:,:,5]).max(2)
    gyro=rms(np.hypot(h[:,:,115:,6],h[:,:,115:,7]))*1000.
    leg=rms(h[:,:,115:,9])*1.e3
    pressure=np.sqrt(np.maximum(0.,h[:,:,:,12:28].mean(2)))
    load=np.sqrt(np.maximum(0.,h[:,:,130:,12:28].mean(2)))
    whole=np.sqrt((pressure**2).mean(2))
    heading=np.cumsum(h[:,:,:,2]*.02,axis=2)
    offset=abs(np.cumsum(20.*(h[:,:,:,0]+1j*h[:,:,:,1])*np.exp(1j*(heading-.01*h[:,:,:,2])),axis=2)).max(2)
    bad=(one<=0.)|(h[:,:,:,3].min(2)<.342)|(tilt>.24)|(h[:,:,:,10].max(2)>20.)
    fixed=np.array([l in ('0','4','8')for l in labels])
    real=np.array([l.startswith('stand') for l in labels])
    round_wheel=np.array([l.endswith('round') for l in labels])
    timing=~(fixed|real)
    assert fixed.any()and timing.any()and (real&~round_wheel).any()and round_wheel.any()
    def avg(t):
        return (.32*t[:,fixed].mean(1)+.205*t[:,timing].mean(1)+
                .22*t[:,real&~round_wheel].mean(1)+.16*t[:,round_wheel].mean(1)+.095*t.max(1))
    def add(z,margin,base=1):
        return pos(z-z[base:base+1]-margin)
    # Preserve the delayed transient, then reduce both the oscillation
    # during a stride and the higher-frequency term near lift-off.
    guard=(16.*pos(8.-mini)+11.*pos(11.-mid)+11.*pos(30.-one)+35.*(mini<=0.)+
           25.*pos(np.minimum(12.,mini[1:2])-mini)+20.*pos(np.minimum(32.,one[1:2])-one)+
           18000.*bad)
    ripple=(2.3*std+2.6*slow+1.2*fast+3.2*wobble+3.3*abs(mean-50.)+
            4.1*abs(wave.mean(2)-50.)+2.3*add(std,.39)+3.0*add(slow,.31))
    form=2.66*leg+2.3*gyro+4.7*add(leg,.25)+5.1*add(gyro,.24)+2.1*offset+4.*add(offset,1.6)
    therm=(91.*load[:,:,12]+35.*load[:,:,0]+437.*load[:,:,7]+77.*whole+
           104.*add(pressure,.019).sum(2)+65.*add(load,.025).sum(2)+
           209.*add(load[:,:,12],.012)+1074.*add(pressure[:,:,7],.0018))
    fixed_loss=(4.*add(std,.1,0)+3.*add(leg,.26,0)+3.1*add(gyro,.21,0)+
                4.1*add(offset,.89,0)+8.*pos(12.-mini))
    emergency=(19.*pos(4.-mini.min(1))+7.*pos(29.-one.min(1))+8.*pos(12.-mid.min(1))+
               42.*(mini<=0.).sum(1)+8.*pos(15.-mini[:,fixed].min(1)))
    quality=avg(guard)+emergency
    motion=avg(ripple)+.85*fixed_loss[:,fixed].mean(1)
    stance=avg(form)
    heat=avg(therm)
    etop=np.sqrt((pressure*pressure).mean(1))
    rises=add(etop,.003)
    heat+=199.*rises.sum(1)+151.*etop[:,12]+93.*etop[:,0]+2500.*rises[:,7]
    motion+=1.9*avg(std)+1.17*avg(slow)+1.9*avg(wobble)
    # Uniform references appear in each generation. Center subtraction
    # only affects the zero of cost, not the relative ranking.
    diff=lambda a:a-a[1]
    order=np.stack([diff(t) for t in (quality,motion,stance,heat)],1)
    table=dict(cost=order@np.array([1.,1.28,.93,1.1]),guard=quality,motion=motion,stance=stance,heat=heat,
        pos=(mini>0.).sum(1).astype(float),m200=mini.min(1),m1=one.min(1),core=mid.min(1),
        sd=std.mean(1),fixed_sd=std[:,fixed].mean(1),leg=leg.mean(1),gyro=gyro.mean(1),
        fixed_leg=leg[:,fixed].mean(1),fixed_gyro=gyro[:,fixed].mean(1),offset=offset.mean(1),
        hr=etop[:,12],fr=etop[:,7],fl=etop[:,0],rms=whole.mean(1),speed=mean.mean(1),mae=abs(mean-50.).mean(1))
    for k in table:assert np.isfinite(table[k]).all()
    return order,table
def environments(a):
    design=plans(a.seed,600)
    worlds={'stand':None}
    for c in env.draw(a.soil,7,20):worlds['stand_'+c['label']]=c
    first=['0','4','8','13','17','v21','stand_00_flat','stand_00_round','stand_02_round',
        'stand_04_uphill','stand_05_left_up','stand_06_wheel_drag']
    more=['0','4','8','10','13','14','15','16','17','18','v2','v7','v19','v27','v40']+[
        k for k in worlds if any(v in k for v in ('_00_','_03_','_06_')) or
                k.endswith(('_wheel_drag','_uphill','_round'))]
    if a.smoke:first=more=['0','4','8','13','stand_00_flat','stand_00_round']
    assert set(first+more)<=set(design)|set(worlds)
    worlds={k:worlds[k]for k in worlds if k in first+more}
    return design,worlds,first,more
def parent():
    d=read(SOURCE)
    assert list(KEYS)==d['keys'] and len(KEYS)==6409
    bank=np.array([r['values']for r in d['options']],'f')
    return bank
def checker():
    d=read(P/'stagec83/c83a/model.json')
    assert d['xml']==digest(XML)and d['script']==digest(P/'leanC83.py') and d['baseline']==digest(Path('baseline.py'))
def argparser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    for k,x in dict(seed=2261281,soil=3018721,workers=7,rounds=7,screen=358,n=48,final=16).items():
        p.add_argument('--'+k,type=int,default=x)
    p.add_argument('--smoke',action='store_true')
    return p
def pilot(a):
    tic=time.monotonic()
    torch.set_num_threads(1)
    checker()
    design,worlds,first,more=environments(a)
    profiles=parent()[[1,5,3]]
    initialize(design,worlds)
    print('start',first,round(time.monotonic()-tic,1))
    from multiprocessing.dummy import Pool
    with Pool(1) as work:
        h=records(work,profiles,first,a.screen)
    reference(h,first)
    print('pilot',h.shape,round(time.monotonic()-tic,1))
    ranks,stats=assess(h,first)
    print(ranks)
    print({k:np.round(t,4).tolist() for k,t in stats.items()})

if __name__=='__main__':pilot(argparser().parse_args())
