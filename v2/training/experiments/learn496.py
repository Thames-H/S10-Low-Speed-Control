"""Optimize the visible support-exchange motion at fixed gait frequency.

Project measured body speed onto complete stride harmonics using linear
least squares. Combine those residuals with every raw sample, including
touchdown transients; never smooth the reported trajectory. Vary both
target geometry before the inverse model and final leg commands. Cross-check
the selected shape in independent closed loop after learning.
"""
from pathlib import Path
import numpy as np
import argparse
from . import learn490 as geometry, learn476 as sim
from .lateral411 import KEYS,save,sha
from .learn476 import good,root

bases={}
def amplitudes(h):
    n=len(h)
    if n not in bases:
        t=np.arange(n)*.02
        theta=t[:,None]*frequency*(2*np.pi)*np.arange(1,9)[None,:]
        x=np.column_stack((np.ones(n),t-t.mean(),np.cos(theta),np.sin(theta)))
        bases[n]=np.linalg.pinv(x)[2:]
    return bases[n]@h

def profile(a):
    values={}
    for field,k in (('together',.0029),('twist',.0015),('wide',.00139),
                      ('height',.00121),('tilt',.00146),('fold',.00136)):
        for m in sim.CADENCE_FREQ:
            j=int(m[1])
            if j>a.modes:continue
            if a.kind=='sparse'and j%2!=int(field in ('fold','wide','tilt')):continue
            if a.kind=='lateral'and field in ('height','tilt','fold'):continue
            values['cadence_'+field+'_'+m]=k/(.79+.13*j**1.27)
    for field,k in [('slide',.00147),('turn',.00112),('diagonal',.000235),('heave',.00018),
                    ('roll',.00021),('split',.00134),('spread',.00134),
                    ('reach',.00068),('center',.00075),('pitch',.00021)]:
        for m in geometry.SHAPE_TERMS:
            j=int(m[1])
            if j>a.modes:continue
            if a.kind=='sparse' and j%2!=int(field in ('split','spread','diagonal','turn','pitch')):continue
            if a.kind=='lateral'and field not in ('slide','turn','split','spread','diagonal'):continue
            if a.kind=='focus'and field not in ('slide','turn','diagonal','heave','roll','pitch'):continue
            values['path_'+field+'_'+m]=k/(.9+.096*j**1.39)
    return values

def norm(h,s,m):
    parts=geometry.norm(h,s,m)
    z=h[s:].astype('d')
    y=z[:,:,1]-.05
    weight=np.array([.82,1.81,1.,1.27,1.,1.34,.89,.93]*2)
    f=amplitudes(y)
    u=1./np.sqrt(len(z))
    parts[0]=np.vstack((parts[0],f*weight[:,None]/.0041,
         y*u/.0075,u*good(.032-z[:,:,1])/.006,u*good(z[:,:,1]-.07)/.007,
         (z[:,:,1].mean(0)-.05)/.00154))
    parts[1]=np.vstack((parts[1],amplitudes(z[:,:,0])/.013,amplitudes(z[:,:,2])/.041,
                good(m['dx']-.0036)/.0025,good(m['yaw']-.0106)/.0057))
    parts[2]=np.vstack((parts[2],amplitudes(z[:,:,6])/.064,amplitudes(z[:,:,7])/.044,
         good(m['dv']-m['dv'][1])/.0039,good(m['slide']-m['slide'][1])/.65))
    parts[3]=np.vstack((parts[3],good(m['effort']-m['effort'][1])/.012,
             good(m['wheel_late']-m['wheel_late'][1])/.00197))
    return parts

def rating(h,m,s,soft,mode):
    raw,overall=geometry.rating(h,m,s,.006*soft,mode)
    z=h[s:].astype('d')
    y=z[:,:,1]
    ff=amplitudes(y)
    amps=np.hypot(ff[:8],ff[8:])
    speed=(np.array([.44,1.3,.44,.71,.36,.82,.23,.39])@amps)*4813
    speed+=root(y-.05)*7361+root(np.diff(y,axis=0))*2576
    speed+=good(.023-y.min(0))*3113+good(y.max(0)-.079)*2586
    speed+=abs(y.mean(0)-.05)*11746+good(.037-m['minimum'])*1984
    def loss(k):return good(m[k]-m[k][1])
    guard=loss('gyro')*2377+loss('dv')*3712+loss('max5')*4777+loss('effort')*803
    guard+=loss('wheel_late')*4456+loss('slide')*21+loss('dx')*3971+loss('yaw')*2721
    if m['plain'][0]:
        guard+=good(m['dv']-.1125)*13488+good(m['gyro']-.0817)*7098
        guard+=good(m['effort']-1.917)*2473+good(m['max5']+.00165)*8874
        guard+=good(2.258-m['clear_min'])*82+good(m['dx']-.00386)*4683
    score=raw+speed*[1.,1.63,.78,1.18,.67][mode]+guard
    return score,overall+speed+guard
def estimate(blocks,amp,d,base,penalty,offset):
    return geometry.original[2](blocks,amp,d,base-origin,penalty,offset)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seed',type=int,default=557031);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--modes',type=int,default=6);p.add_argument('--gens',type=int,default=38)
    p.add_argument('--ticks',type=int,default=377);p.add_argument('--mode',type=int,default=1)
    p.add_argument('--kind',choices=['sparse','focus','lateral','all'],default='sparse')
    p.add_argument('--radius',type=float,default=.315)
    p.add_argument('--scenes',nargs='+',default=['flat','flat','flat','seat4','flat','seat8',
                                                 'flat','flat','seat0'])
    a=p.parse_args()
    if not 1<=a.modes<=6 or a.ticks<300:raise ValueError(a)
    x=sim.load_params(a.source)[1].numpy()
    frequency=float(x[KEYS.index('freq')])
    cols=profile(a)
    origin=np.array([x[KEYS.index(k)]/v for k,v in cols.items()])
    sim.profile=profile;sim.norm=norm;sim.rating=rating;sim.estimate=estimate
    sim.train(a)
    save(Path('experiments/stage476')/a.name/'frequency.json',dict(
        kind=a.kind,modes=a.modes,frequency=frequency,script=sha(Path(__file__))))
