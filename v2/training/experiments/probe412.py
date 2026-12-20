"""Local multi-input impulse response of the lateral gait in MuJoCo.

Measure both signed perturbations of each spline or gait coefficient.
Reserve all central rows, including cases with poor response or loads.
"""
from pathlib import Path
import time,argparse
import numpy as np
import torch
from . import lateral411 as lat
from .lateral411 import KEYS,CONFIG,START,load_params,sha,read,save,run,rows,csvwrite

S=Path('experiments/stage412')
KNOTS={'glide':.0052,'spin':.0048,'drive':.14,'steer':.092,'tilt':.009}
EARLY={f'lat_{m}_{j:02}':v for m,v in KNOTS.items() for j in range(20)}
FEEDBACK=dict(lat_heading=.11,lat_rate=.008,lat_damping=.025,lat_roll=.016,lat_extend=.093,lat_steer=.49)
BANDS={'sway':.0029,'twist':.0020,'balance':.0015,'roll_speed':.071,
       'knee_roll':.003,'knee_pitch':.0021,'knee_diag':.003,'steer':.056}
PERIODIC={f'{k}_{w}':v for k,v in BANDS.items()for w in ('c1','s1','c2','s2','c3','s3')}
BALANCE=dict(height_c=.00031,height_s=.00031,height_4c=.00009,height_4s=.00009,
              ff_x=.0085,side_roll_zero=.00031,loop=.006,side_rate=.068,side_gain=.0028,
              y_gain=.031,load=.012,roll_d=.0028,roll_k=.012,lead=.0034,
              y_damp=.032,offset=.007,estimate=.0033,head_damp=.06,head_fade=.072)
VARIATIONS=dict(entry={**EARLY,**FEEDBACK},steady={**PERIODIC,**BALANCE,**FEEDBACK},
                 both={**EARLY,**PERIODIC,**BALANCE,**FEEDBACK})
def stencil(base,spans,amplitude):
    keys=list(spans)
    col=[KEYS.index(k) for k in keys]
    n=len(keys)
    delta=amplitude*np.array(list(spans.values()))
    lo,hi=np.array([CONFIG[k][:2] for k in keys]).T
    values=np.repeat(base[None],2*n+1,axis=0)
    for j,sign in enumerate((1,-1)):
        values[1+j*n+np.arange(n),col]=np.maximum(lo,np.minimum(hi,base[col]+sign*delta))
    return values

@torch.no_grad()
def measure(args):
    torch.set_num_threads(1)
    origin=load_params(args.source)[1].numpy()
    folder=S/args.name
    folder.mkdir(parents=True,exist_ok=False)
    spans=VARIATIONS[args.kind]
    inputs=stencil(origin,spans,args.amplitude)
    start=time.monotonic()
    save(folder/'plan.json',dict(source=str(args.source),source_sha=sha(args.source),
         keys=list(KEYS),spans=spans,actors=len(inputs),steps=args.steps,
         kind=args.kind,amplitude=args.amplitude,scenes=args.scenes,
         control=sha(Path('s10/control.py')),probe=sha(Path(__file__)),latent=sha(Path(lat.__file__))))
    print('perturbations',inputs.shape,args.scenes,flush=True)
    driver=lat.make_dynamic(len(inputs))
    for name in args.scenes:
        world=lat.load_world(name,args.steps)
        info,logs=run(driver,world,inputs,args.workers,trace=True)
        np.savez_compressed(folder/(name+'.npz'),actors=inputs,logs=logs,reference=world[2])
        csvwrite(folder/(name+'.csv'),rows(info,0,name))
        print(name,len(inputs),'upright',int(info['upright'].sum()),'base and best',flush=True)
        for key in ['yaw','yawrms','dx','wave','gyro','dv','max5']:
            print(key,*np.round([info[key][0],info[key].min()],6),flush=True)
        print('elapsed',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind',choices=VARIATIONS,default='entry')
    ap.add_argument('--source',type=Path,default=START)
    ap.add_argument('--name',required=True)
    ap.add_argument('--steps',type=int,default=220)
    ap.add_argument('--scenes',nargs='+',default=['flat','seat0','seat8'])
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--amplitude',type=float,default=1.)
    measure(ap.parse_args())
