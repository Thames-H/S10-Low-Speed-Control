"""Screen rolling acceleration parameters on paired MuJoCo approaches.

The initial low-speed trajectory is shared for all wheel corrections.
Candidate zero is the supplied recovery without the rolling extension.
Keep the same integration horizon for every policy in a trial. Dedicated
ONNX comparisons from a fresh start are still required after selection.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
import baseline as b
from .batch import Domain
from .approach import schedule
from .protocol import schedule as standard,Initial
from .terrain import obstacle
from .transfer_sim import starts
from .walk_eval import replay, runtime

CASES=[]
STATE=mj.mjtState.mjSTATE_INTEGRATION

def snapshot(init):
    """Serialize only the integration state and the observation seen at the switch."""
    model=init.m[0]
    state=np.empty(mj.mj_stateSize(model,STATE))
    mj.mj_getState(model,init.starts[0],state,STATE)
    return state,init.obs[0]

def restore(spec,domain,state,obs):
    model=obstacle(spec.height,spec.terrain,spec.start)
    if domain!=Domain():domain.apply(model)
    if (state.shape!=(mj.mj_stateSize(model,STATE),) or state.dtype!=np.float64 or
            obs.shape!=(57,) or obs.dtype!=np.float32 or
            not np.isfinite(state).all() or not np.isfinite(obs).all()):
        raise ValueError('Invalid handover state')
    data=mj.MjData(model)
    # The actuator targets come from the saved observation. A separate
    # mj_forward here could change the warm-start of the first solve.
    mj.mj_setState(model,data,state,STATE)
    return Initial(model,data,obs.copy(),domain,20)

def prepare_case(task):
    policy,spec,domain=task
    init,_=starts(policy,[round(spec.leadin*50)],spec.terrain,spec.height,spec.start,domain,axes=(0,))
    return snapshot(init)

def fingerprint(digest,specs):
    scene=b.SRC/'mjcf/S10.xml'
    meshes=[b.SRC/'meshes'/e.attrib['file'] for e in ET.parse(scene).iter('mesh') if 'file' in e.attrib]
    files=[Path(__file__),b.POLICY,Path(b.__file__),scene,*meshes,Path('build/physics.so'),
           *(Path(__file__).with_name(f+'.py') for f in ('batch','transfer_sim','terrain','protocol'))]
    data=dict(model=digest,engine=mj.mj_version(),runtime=b.ort.__version__,
              files=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
              cases=[(asdict(s),asdict(d)) for s,d in specs])
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()

def initial_states(policy,specs,cache,workers,digest):
    key=fingerprint(digest,specs)
    if cache.is_file():
        with np.load(cache,allow_pickle=False) as data:
            if data['fingerprint'].item()!=key:
                raise ValueError('Cached trajectories use different policies, simulations or cases')
            states,obs=data['states'],data['obs']
    else:
        with mp.get_context('fork').Pool(workers) as pool:
            rows=pool.map(prepare_case,[(policy,s,d) for s,d in specs],chunksize=1)
        states,obs=map(np.stack,zip(*rows))
        cache.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent,delete=False) as f:
            np.savez(f,fingerprint=key,states=states,obs=obs)
        Path(f.name).replace(cache)
    if len(states)!=len(specs) or len(obs)!=len(specs):
        raise ValueError('Incomplete handover states')
    for (spec,domain),state,o in zip(specs,states,obs):
        yield spec,restore(spec,domain,state,o),round(spec.leadin*50)

def trials(seed,count):
    for s in standard(True):
        if s.name.startswith('approach_'):
            yield s,Domain()
    for s,d in schedule(seed,count):
        if s.name.endswith('_x'):
            yield s,d

def compare(task):
    index,params,impact=task
    stock=b.policy_session(b.POLICY)
    test=runtime(params)
    rows={}
    for spec,init,ticks in CASES:
        duration,v,_,_=spec.commands[1]
        rows[spec.name]=replay(test,stock,init,[(0,ticks)],spec.terrain,spec.height,spec.start,v,
                               None,tick_count=round(50*duration),impact=impact)[0]
    return dict(index=index,params=params,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--standard',type=Path,required=True,help='completed terrain summary')
    p.add_argument('--paired',type=Path,required=True,help='completed approach summary')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--blocks',type=int,nargs='+')
    p.add_argument('--indexes',type=int,nargs='+')
    p.add_argument('--resume',action='store_true',help='reuse saved complete rows from the same trial set')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--impact',action='store_true',help='retain first obstacle-contact measurements')
    p.add_argument('--starts',type=Path,help='optional cache for common approach states before the switch')
    args=p.parse_args()
    ref=json.loads(args.standard.read_text())
    extra=json.loads(args.paired.read_text())
    bank=json.loads(args.bank.read_text())['options']
    indices=args.indexes or list(range(len(bank)))
    policy=json.loads(args.policy.with_suffix('.json').read_text())
    sha=hashlib.sha256(args.policy.read_bytes()).hexdigest()
    if sha!=policy['policy_sha256'] or any(d['meta']['candidate_sha256']!=sha for d in (ref,extra)):
        raise ValueError('Reference files must correspond to the input policy')
    reference={**ref['trials'],**extra['trials']}
    meta=extra['meta']
    if len(set(indices))!=len(indices) or min(indices)<0 or max(indices)>=len(bank):
        raise ValueError('Invalid policy index list')
    signature=dict(policy=sha,bank=hashlib.sha256(args.bank.read_bytes()).hexdigest(),
                   seed=meta['seed'],count=meta['blocks'],blocks=args.blocks,
                   sources=[hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.standard,args.paired)])
    if args.impact:signature['impact']=True
    results=[]
    if args.resume and args.out.exists():
        old=json.loads(args.out.read_text())
        if any(old.get(k)!=v for k,v in signature.items()):
            raise ValueError('Changed rolling test inputs')
        results=old['results']
        done={r['index'] for r in results}
        if not done.issubset(indices) or len(results)!=len(done):
            raise ValueError('Unexpected saved rows')
        indices=[i for i in indices if i not in done]
        if not indices:return
    def save():
        tmp=args.out.with_suffix('.tmp')
        data=dict(**signature,results=results)
        tmp.write_text(json.dumps(data,allow_nan=False)+'\n')
        tmp.replace(args.out)
    CASES.clear()
    specs=[]
    for spec,domain in trials(meta['seed'],meta['blocks']):
        if (args.blocks and not spec.name.startswith('approach_') and
                int(spec.name.split('_')[1]) not in args.blocks):
            continue
        specs.append((spec,domain))
    if args.starts:
        CASES.extend(initial_states(args.policy,specs,args.starts,args.workers,sha))
    else:
        for spec,domain in specs:
            tick=round(spec.leadin*50)
            init,_=starts(args.policy,[tick],spec.terrain,spec.height,spec.start,domain,axes=(0,))
            CASES.append((spec,init,tick))
    print('cases',len(CASES),'policies',len(indices),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with mp.get_context('fork').Pool(args.workers) as pool:
        for row in pool.imap_unordered(compare,[(i,bank[i],args.impact) for i in indices]):
            items=row['rows']
            lost=[name for name,z in items.items() if reference[name]['official']['clear'] and not z['clear']]
            if (row['index']==0 and (policy['recovery']==bank[0] or
                    ('rolling' not in policy['recovery'] and 'rolling' not in bank[0]))):
                for name,z in items.items():
                    candidate=reference[name]['candidate']
                    if (candidate['clear']!=z['clear'] or abs(candidate['end_xyz'][0]-z['last'])>1.e-8):
                        raise ValueError('Baseline trajectory changed '+name)
            passed=sum(z['clear'] for z in items.values())
            metrics={k:[float(np.mean(a)),float(max(a))] for k in
                     ('full_peak','full_gyro','torque','leg_delta','peak_tilt_deg')
                     for a in [[r[k] for r in items.values()]]}
            falls=sum(not z['upright'] for z in items.values())
            row.update(lost=lost,passed=passed,falls=falls,metrics=metrics)
            results.append(row)
            if len(results)%3==0:save()
            print(row['index'],passed,'lost',len(lost),'falls',falls,'peak',
                  round(metrics['full_peak'][1],2),'mean',round(metrics['torque'][0],3),flush=True)
    results.sort(key=lambda r:(r['falls'],len(r['lost']),-r['passed'],r['metrics']['full_peak'][1]))
    save()

if __name__=='__main__':
    main()
