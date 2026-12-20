"""Fit smooth three-sample references by measuring each individual coefficient."""
from pathlib import Path
import argparse
import numpy as np
from . import learn476 as sim
from .lateral411 import KEYS,save,sha
from s10.control import SHAPE_TERMS,SHAPE_FIELDS
original=sim.norm,sim.rating,sim.estimate
def profile(a):
    scales=dict(slide=.00178,turn=.00119,spread=.00152,split=.0021,
             heave=.00024,roll=.00028,pitch=.00024,diagonal=.000305,center=.00087,reach=.00087)
    spans={}
    for key,size in scales.items():
        for term in SHAPE_TERMS:
            j=int(term[-1])
            if j>a.modes:continue
            if a.kind=='even' and j%2!=int(key in ('turn','spread','split','diagonal','pitch','reach')):continue
            if a.kind=='leg'and key in ('reach','center'):continue
            if a.kind=='coarse'and key in ('heave','center','reach','spread'):continue
            spans['path_'+key+'_'+term]=size/(.82+.095*j**1.35)
    return spans
def norm(h,s,m):
    items=original[0](h,s,m)
    z=h[s:].astype('d');y=z[:,:,1]
    g=1./np.sqrt(len(z))
    f=np.diff(y,axis=0)
    x=z[:,:,0];t=z[:,:,2]
    items[0]=np.vstack([items[0],g*(y-.05)/.0086,(m['mean']-.05)/.00148,g*f/.018,
              (y.mean(0)-.05)/.00164,g*sim.good(.023-y)/.009])
    items[1]=np.vstack([items[1],g*x/.014,g*t/.054,m['endx']/.0047,m['yawend']/.012])
    items[2]=np.vstack([items[2],g*z[:,:,9]/.121,sim.good(m['dv']-.110)/.0054,
        sim.good(m['slide']-3.21)/.77,sim.good(2.31-m['clear_min'])/.478,
        g*sim.good(z[:,:,9]-.145)/.074,m['step_jolt']/.008])
    items[3]=np.vstack([items[3],sim.good(m['max5']-m['max5'][1])/.0037,
          sim.good(m['effort']-m['effort'][1])/.032,m['wheel_late']/.019])
    return items
def rating(h,m,s,soft,mode):
    q=h[s:].astype('d')
    y=q[:,:,1]
    def below(k,t):return sim.good(t-m[k])
    def above(k,t):return sim.good(m[k]-t)
    def gain(k):return above(k,m[k][1])
    # The warmup motion is frozen. The comparison here focuses on
    # continued, close-to-constant motion under alternating support.
    err=sim.root(y-.05)
    track=err*6634+sim.root(np.diff(y,axis=0))*4156
    track+=abs(np.mean(y,axis=0)-.05)*12381+abs(m['mean']-.05)*5874
    track+=sim.good(.022-y.min(0))*1747+sim.good(y.max(0)-.083)*1324
    track+=np.sum(sim.good(-y),axis=0)*243+sim.good(-y.min(0))*1945
    pose=sim.root(q[:,:,0])*2796+sim.root(q[:,:,2])*859+gain('dx')*3677+gain('yaw')*2362
    pose+=m['yawlate']*1641+m['xrms']*1142
    ride=sim.root(q[:,:,6])*636+sim.root(q[:,:,7])*564+sim.root(q[:,:,9])*1458
    ride+=above('dv',.112)*3526+gain('dv')*3937+gain('gyro')*1495
    ride+=sim.root(sim.good(q[:,:,9]-.139))*814+gain('slide')*29+above('slide',3.78)*24
    ride+=below('clear_min',2.265)*51+below('clear_min',1.96)*87
    power=m['wheel_late']*3127+gain('max5')*4723+gain('frrms')*4729
    power+=m['effort']*133+gain('effort')*842+gain('power')*23
    if m['plain'][0]:
        power+=above('max5',-.0015)*6112+above('effort',m['effort'][0])*830
        ride+=above('dv',.1128)*4824+above('gyro',.082)*1725
        pose+=above('yaw',.0118)*4619+above('dx',.004)*4968
    weights=[(1.,1.,1.,1.),(1.6,.79,.77,.76),(.93,.86,1.48,1.),
              (1.37,.73,.81,1.4),(1.,1.26,.88,1.28)][mode]
    raw=soft+1.e5*(1.-m['upright'])
    return sum(w*v for w,v in zip(weights,[track,pose,ride,power]))+raw,track+pose+ride+power+raw
def estimate(blocks,amp,d,base,penalty,offset):
    return original[2](blocks,amp,d,base-origin,penalty,offset)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--source',type=Path,required=True);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seed',type=int,default=7400);p.add_argument('--modes',type=int,default=5)
    p.add_argument('--kind',choices=['even','leg','coarse','full'],default='full')
    p.add_argument('--radius',type=float,default=.58);p.add_argument('--gens',type=int,default=33)
    p.add_argument('--ticks',type=int,default=353);p.add_argument('--mode',type=int,default=1)
    p.add_argument('--scenes',nargs='+',default=['flat','flat','seat4','flat','flat','seat0','flat','seat8'])
    a=p.parse_args()
    if not 1<=a.modes<=6 or a.ticks<250:raise ValueError(a)
    x=sim.load_params(a.source)[1].numpy()
    cols=profile(a)
    origin=np.array([x[KEYS.index(k)]/v for k,v in cols.items()])
    sim.profile=profile;sim.norm=norm;sim.rating=rating;sim.estimate=estimate
    sim.train(a)
    save(Path('experiments/stage476')/a.name/'motion.json',dict(kind=a.kind,modes=a.modes,script=sha(Path(__file__))))
