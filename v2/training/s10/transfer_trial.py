"""Run fresh randomized four-step approaches with all three frozen controllers.

The original probe is a local diagnostic. These additional trials randomize
height, starting position, phase and approach speed, and alternate dynamics.
All three rollouts start from copies of the same settled state.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

import numpy as np
from . import approach as a

ROOT=Path('results/transfer')
PLAN=ROOT/'plan.json'
POLICIES={'official':a.b.POLICY,'candidate':Path('models/s10_low_speed.onnx'),
          'transfer':Path('models/s10_transfer.onnx')}
ROLES=tuple(POLICIES)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_plan(path=PLAN):
    plan=json.loads(path.read_text())
    hashes={k.stem:sha(k) for k in list(POLICIES.values())[1:]}
    if plan['model_sha256']!=hashes or sha(POLICIES['official'])!=plan['official_sha256']:
        raise ValueError('Unexpected policy in paired trial')
    if plan['official_sha256']!=a.b.POLICY_SHA256:raise ValueError('Different reference')
    if plan['near']!=dict(seed=842131,n=216,duration_ticks=[115,145],
                          start_mm=[1390,1690],height_mm=[67,73],speed_cm_s=[75,80],
                          even_indices='nominal',odd_indices='perturbed'):
        raise ValueError('Changed stair schedule')
    if plan['broad']!=dict(seed=854723,blocks=64):raise ValueError('Changed broad schedule')
    return plan


def schedule(settings):
    rng=np.random.default_rng(settings['seed'])
    def draw(key):
        lo,hi=settings[key]
        return int(rng.integers(lo,hi+1))
    for i in range(settings['n']):
        lead=draw('duration_ticks')/50
        start=draw('start_mm')/1000
        height=draw('height_mm')/1000
        speed=draw('speed_cm_s')/100
        group='perturbed' if i%2 else 'nominal'
        domain=a.Domain()
        if i%2:
            domain=a.Domain(friction=float(rng.uniform(.78,1.18)),mass=float(rng.uniform(0.,1.)),
                            com=float(rng.uniform(-.012,.012)),kp=float(rng.uniform(.95,1.05)),
                            kd=float(rng.uniform(.95,1.05)),wheel=float(rng.uniform(.95,1.05)),
                            latency=int(rng.integers(1,6)))
        name=f'{group}_{i:03d}_stairs_yaw'
        yield a.Trial(name,((lead,0.,0.,.05),(7.,speed,0.,0.)),'stairs',height,start,lead),domain


def run_trial(job):
    spec,domain=job
    model=a.obstacle(spec.height,spec.terrain,spec.start)
    if domain!=a.Domain():domain.apply(model)
    factory=a.b.policy_session(POLICIES['official'])
    state,obs=a.prepare(model,factory,domain)
    init=a.Initial(model,state,obs,domain,20)
    row=dict(spec=asdict(spec),domain=asdict(domain))
    slow=round(spec.leadin*50)
    for role,path in POLICIES.items():
        actor=factory if role=='official' else a.b.policy_session(path)
        rec,(qpos,actions,metrics,cmd)=a.rollout(actor,spec,model,init,True)
        rec['phases']=a.phases(metrics,spec.leadin)
        rec['clearance']=a.clearance(spec,qpos)
        rec['slow_sha256']=hashlib.sha256(qpos[:slow+1].tobytes()+actions[:slow].tobytes()).hexdigest()
        if role=='official':first=qpos[0].copy()
        np.testing.assert_array_equal(first,qpos[0])
        np.testing.assert_array_equal(a.commands(spec),cmd)
        row[role]=rec
    check_trial(spec,domain,row)
    return spec.name,row


def check_trial(spec,domain,row):
    if (row['domain']!=asdict(domain) or json.dumps(asdict(spec),sort_keys=True)!=
            json.dumps(row['spec'],sort_keys=True)):
        raise ValueError('Changed geometry, schedule or disturbance')
    signature=hashlib.sha256(a.commands(spec).tobytes()).hexdigest()
    for role in ROLES:
        rec=row[role]
        a.check_clearance(rec)
        a.check_phases(rec,spec.leadin)
        if (signature!=rec['command_sha256'] or
                rec['upright']!=(rec['peak_tilt_deg']<45 and rec['z_min']>.235) or
                not np.isclose(rec['end_xyz'][0]-spec.start-1.44,rec['clearance']['end_margin_m'])):
            raise ValueError('Invalid stair trajectory '+spec.name)
    if (row['candidate']['slow_sha256']!=row['transfer']['slow_sha256'] or
            row['candidate']['phases']['slow']!=row['transfer']['phases']['slow']):
        raise ValueError('Change before acceleration '+spec.name)


def load(path,plan=PLAN):
    doc=json.loads(path.read_text())
    meta=check_plan(plan)
    if doc['plan_sha256']!=sha(plan):raise ValueError('Mismatched plan')
    jobs=list(schedule(meta['near']))
    if set(doc['trials'])!={s.name for s,d in jobs}:raise ValueError('Incomplete set of trials')
    for s,d in jobs:check_trial(s,d,doc['trials'][s.name])
    return doc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'near.json')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.workers<1:p.error('Positive worker count required')
    if not args.verify:
        plan=check_plan()
        jobs=list(schedule(plan['near']))
        doc=dict(plan_sha256=sha(PLAN),runtime=a.b.runtime_version(),trials={})
        target=args.out
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if not args.resume:raise ValueError('Choose a fresh output path or specify --resume')
            old=json.loads(target.read_text())
            if dict(old,trials={})!=doc:raise ValueError('Different model or runtime')
            doc=old
        trials=doc['trials']
        def save():
            tmp=target.with_suffix('.partial')
            tmp.write_text(json.dumps(doc,allow_nan=False)+'\n')
            tmp.replace(target)
        todo=[j for j in jobs if j[0].name not in trials]
        if todo:
            with mp.get_context('fork').Pool(args.workers)as pool:
                for name,row in pool.imap_unordered(run_trial,todo):
                    trials[name]=row
                    if len(trials)%12==0:
                        save()
                        print('stairs',len(trials),'/',len(jobs),flush=True)
        doc['trials']={s.name:trials[s.name] for s,_ in jobs}
        save()
    data=load(args.out)['trials']
    print('Identical low-speed traces',len(data))
    for role in ROLES:
        print(role,'clear',sum(v[role]['clear']for v in data.values()),
              'upright',sum(v[role]['upright']for v in data.values()))


if __name__=='__main__':main()
