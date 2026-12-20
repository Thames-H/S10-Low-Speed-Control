"""Freeze a fresh, paired perturbation test and the independent random seeds.

The slopes and friction increments here are probes of sensitivity, not
identified parameters of a physical S10. Keep each configuration and
all failures. The benchmark concerns only the three isolated commands.
"""
import argparse,hashlib,json
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from s10.validate import jobs,Domain
from .transfer310 import write,sha

OUT=Path('experiments/stage356')
PARTS={
    'flat':{},
    'uphill':dict(incline_x_deg=.5),
    'downhill':dict(incline_x_deg=-.5),
    'left_up':dict(incline_y_deg=.5),
    'right_up':dict(incline_y_deg=-.5),
    'leg_drag':dict(leg_loss=.075,leg_drag=.05),
    'wheel_drag':dict(loss=.10),
    'round':dict(wheel_shape='capsule'),
}
PLANS={'screen':(479627,12,20),'replicate':(721553,16,30),'check':(153971,16,30)}
RANDOM={'screen':(639175,96,20),'replicate':(329921,256,60),'check':(759467,256,60)}
SEATED={'screen':(899071,30,15),'replicate':(210821,66,20),'check':(580213,66,20)}
BARRIERS={'screen':(870179,969077,384,64),'replicate':(367739,561233,896,144),
          'check':(372713,291017,896,144)}

def draw(seed,n,seconds):
    opts=SimpleNamespace(mode='random',seed=seed,count=n,seconds=seconds)
    result=[]
    for i,(key,d,cmd,t,settle,_,base)in enumerate(jobs(opts,{})):
        assert key=='holdout_%03d'%i and t==seconds
        np.testing.assert_array_equal(cmd,np.eye(3)*.05)
        # Identical physics except for the named change. Use the same
        # noise series for both actors and each version in this block.
        for kind,change in PARTS.items():
            props=asdict(d)
            props.update(change)
            domain=asdict(Domain(**props))
            result.append(dict(label='%02d_%s'%(i,kind),domain=domain,seed=base+1000,
                               block=i,kind=kind,settle=settle))
    assert len(result)==n*len(PARTS)and len(set(v['label']for v in result))==len(result)
    return result

def make(label):
    seed,count,seconds=PLANS[label]
    trials=draw(seed,count,seconds)
    p=Path('experiments')
    deps=[p/'trial356.py',p/'seat270.py',p/'frontier/paircase.py',Path('s10/batch.py'),
          Path('s10/validate.py'),Path('sources/policy.onnx')]
    cfg=dict(label=label,blocks=count,seed=seed,seconds=seconds,trials=trials,
             random=dict(zip(('seed','count','seconds'),RANDOM[label])),
             seated=dict(zip(('seed','count','seconds'),SEATED[label])),
             barriers=dict(zip(('near_seed','broad_seed','near_trials','broad_blocks'),BARRIERS[label])),
             changes=PARTS,inputs={str(k):sha(k)for k in deps})
    return (json.dumps(cfg,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    seen=set()
    for plan in PLANS:
        data=make(plan)
        out=OUT/(plan+'.json')
        write(out,data,args.verify)
        rows=json.loads(data)['trials']
        freeze={json.dumps(d['domain'],sort_keys=True)for d in rows}
        assert not seen.intersection(freeze)and len(freeze)==len(rows)
        seen|=freeze
        print(plan,len(rows),hashlib.sha256(data).hexdigest())
