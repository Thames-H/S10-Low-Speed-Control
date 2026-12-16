"""Compare independent ONNX controllers after a single slow approach.

Randomize switch phase, obstacle geometry and forward command together.
Each block is a matched set: the three axes see the same schedule and
the same physical settings, each on one step, a beam and four stairs.
These are synthetic conditions. No output is used in the policy.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import baseline as b
from .batch import Domain, prepare
from .protocol import Trial, Initial, commands, rollout
from .terrain import obstacle

AXES = ('x','y','yaw')
SHAPES = ('step','beam','stairs')
SEED = 359157
BLOCKS = 48
ROLES = ('official','candidate')
METRICS = ('gyro_rms','leg_delta_rms','torque_rms','torque_peak','total_abs_power_W')

def phases(out,leadin):
    """Retain measurements before and after a switch at the control tick.

    The first second overlaps the full seven seconds of forward travel.
    Only the slow and forward intervals partition the complete trajectory.
    """
    tick=round(leadin*50)
    if tick<1 or out.shape!=(tick+350,48) or not np.isfinite(out).all():
        raise ValueError('Unexpected approach history')
    def interval(h):
        joint=np.sqrt(h[:,12:28].mean(0,dtype=float))
        return dict(steps=len(h),per_joint_rms=joint.tolist(),
                    gyro_rms=float(np.sqrt(np.sum(np.square(h[:,6:8],dtype=float),1).mean())),
                    leg_delta_rms=float(np.sqrt(np.square(h[:,9],dtype=float).mean())),
                    torque_rms=float(np.sqrt(np.square(joint).mean())),
                    torque_peak=float(h[:,10].max()),total_abs_power_W=float(h[:,11].mean(dtype=float)))
    return dict(slow=interval(out[:tick]),first=interval(out[tick:tick+50]),
                forward=interval(out[tick:]))

def check_phases(record,leadin):
    """Check duration and recombine independent moments across the switch."""
    parts=record['phases']
    ticks=round(leadin*50)
    sizes=dict(slow=ticks,first=50,forward=350)
    if parts.keys()!=sizes.keys():raise ValueError('Incomplete switch intervals')
    def close(a,b):
        if not np.allclose(a,b,rtol=2.e-6,atol=1.e-8):
            raise ValueError('Inconsistent approach measurements')
    for key,expected in sizes.items():
        r=parts[key]
        if (r['steps']!=expected or len(r['per_joint_rms'])!=16 or
                not all(np.isfinite(x) and x>=0 for x in r['per_joint_rms']+[r[m] for m in METRICS])):
            raise ValueError('Invalid switch interval')
        close(np.sqrt(np.mean(np.square(r['per_joint_rms']))),r['torque_rms'])
    a,b=parts['slow'],parts['forward']
    if parts['first']['torque_peak']>b['torque_peak']:raise ValueError('Impossible peak')
    close(record['torque_peak'],max(a['torque_peak'],b['torque_peak']))
    for m in ('per_joint_rms','gyro_rms','leg_delta_rms','total_abs_power_W'):
        p=1 if m=='total_abs_power_W' else 2
        moment=(ticks*np.power(a[m],p)+350*np.power(b[m],p))/(ticks+350)
        close(record[m],moment**(1/p))

def paired_phases(doc,cases,legacy=False):
    """Keep success selection separate. Give every paired trial equal weight."""
    old=all('phases' not in doc['trials'][r['case']][k] for r in cases for k in ROLES)
    if old and not legacy:raise ValueError('Missing approach intervals')
    names=['whole'] if old else ['whole','slow','first','forward']
    measurements=[]
    for row in cases:
        item=doc['trials'][row['case']]
        if not old:
            for k in ROLES:check_phases(item[k],row['slow_s'])
        both=row['official_clear'] and row['candidate_clear']
        for phase in names:
            line=dict(case=row['case'],axis=row['axis'],phase=phase,both_clear=both)
            for role in ROLES:
                actor=item[role]
                result=actor if phase=='whole' else actor['phases'][phase]
                for m in METRICS:line[role+'_'+m]=result[m]
            measurements.append(line)
    summary=[]
    for axis in ('all',*AXES):
        for phase in names:
            group=[x for x in measurements if x['phase']==phase and axis in ('all',x['axis'])]
            for matched in (False,True):
                sub=[x for x in group if not matched or x['both_clear']]
                if not sub:continue
                row=dict(axis=axis,phase=phase,both_clear=matched,n=len(sub))
                for m in METRICS:
                    for k in ROLES:
                        field=k+'_'+m
                        row[field]=float(np.mean([x[field] for x in sub]))
                    row['increased_'+m]=sum(x['candidate_'+m]>x['official_'+m] for x in sub)
                summary.append(row)
    return summary,measurements

def schedule(seed=SEED,blocks=BLOCKS):
    """Alternate nominal and perturbed dynamics, keeping the unit in SI."""
    if blocks<2 or blocks%2:
        raise ValueError('Give an even number of blocks, at least two')
    rng=np.random.default_rng(seed)
    for i in range(blocks):
        duration=int(rng.integers(70,346))/50
        height=int(rng.integers(50,81))/1000
        edge=int(rng.integers(1150,1651))/1000
        speed=int(rng.integers(75,101))/100
        domain=Domain()
        group='nominal'
        if i%2:
            group='perturbed'
            domain=Domain(friction=float(rng.uniform(.78,1.18)),
                          mass=float(rng.uniform(0.,1.)),
                          com=float(rng.uniform(-.012,.012)),
                          kp=float(rng.uniform(.95,1.05)),kd=float(rng.uniform(.95,1.05)),
                          wheel=float(rng.uniform(.95,1.05)),latency=int(rng.integers(1,6)))
        for kind in SHAPES:
            for a,axis in enumerate(AXES):
                name=f'{group}_{i:03d}_{kind}_{axis}'
                vec=tuple((np.eye(3)[a]*.05).tolist())
                spec=Trial(name,((duration,*vec),(7.,speed,0.,0.)),kind,height,edge,duration)
                yield spec,domain

def paired_blocks(cases):
    """One row for each common schedule, preserving the nine paired outcomes."""
    fields=('condition','block','height_mm','distance_m','slow_s','speed_m_s',
            'friction','mass','com','kp','kd','wheel','latency')
    grouped={}
    for row in cases:
        grouped.setdefault(row['block'],[]).append(row)
    slots=[kind+'_'+axis for kind in SHAPES for axis in AXES]
    blocks=[]
    for group in (grouped[k] for k in sorted(grouped)):
        block={k:group[0][k] for k in fields}
        wins={};before=after=0
        for row in group:
            key=row['terrain']+'_'+row['axis']
            if key in wins or any(row[k]!=v for k,v in block.items()):
                raise ValueError('Repeated slot or changed conditions in the same block')
            x,y=int(row['official_clear']),int(row['candidate_clear'])
            if x not in (0,1) or y not in (0,1) or row['difference']!=y-x:
                raise ValueError('Invalid paired clearance flags')
            before+=x
            after+=y
            wins[key]=('neither','gain','loss','both')[2*x+y]
        if set(wins)!=set(slots):
            raise ValueError('Need three approaches on all three obstacles per block')
        block.update(official=before,candidate=after,lost=list(wins.values()).count('loss'),
                     gained=list(wins.values()).count('gain'),**{k:wins[k] for k in slots})
        blocks.append(block)
    return blocks

def clearance(spec,states):
    """Diagnose the existing progress, height and lateral tests at 50 Hz."""
    tick=round(spec.leadin*50)
    if (states.ndim!=2 or states.shape[0]!=tick+351 or states.shape[1]<3 or
            not np.isfinite(states[:,:3]).all() or spec.terrain not in SHAPES):
        raise ValueError('Expected a complete low-speed and forward trajectory')
    goal=spec.start+.48+(.96 if spec.terrain=='stairs' else 0.)
    height=spec.height*{'step':1,'beam':0,'stairs':4}[spec.terrain]+.25
    x=states[tick:,0]-goal
    z=states[tick:,2]-height
    cross=np.flatnonzero(x>=0.)
    valid=(x>=0.)&(z>0.)
    return dict(x_margin_m=float(np.min(x[-50:])),z_margin_m=float(np.min(z[-50:])),
                lane_margin_m=float(2.5-np.abs(states[:,1]).max()),
                end_margin_m=float(x[-1]),first_cross_s=float(cross[0]/50) if len(cross) else None,
                final_valid_ticks=int(np.cumprod(valid[:0:-1]).sum()))

def check_clearance(record):
    d=record['clearance']
    x,z,lane,end=(d[k] for k in ('x_margin_m','z_margin_m','lane_margin_m','end_margin_m'))
    first=d['first_cross_s']
    ticks=d['final_valid_ticks']
    if (not np.isfinite([x,z,lane,end]).all() or x>end or lane>2.5 or
            type(ticks)!=int or not 0<=ticks<=350 or
            (first is None and (end>=0. or ticks)) or
            (first is not None and (not 0.<=first<=7. or first*50>351-ticks+1.e-8)) or
            (ticks>=50)!=(x>=0 and z>0.) or
            record['clear']!=(record['upright'] and ticks>=50 and lane>0.)):
        raise ValueError('Inconsistent clearance or final one-second interval')

def evaluate(job):
    spec,domain,policy=job
    model=obstacle(spec.height,spec.terrain,spec.start)
    if domain!=Domain():
        domain.apply(model)
    stock=b.policy_session(b.POLICY)
    state,obs=prepare(model,stock,domain)
    init=Initial(model,state,obs,domain,20)
    row=dict(spec=asdict(spec),domain=asdict(domain))
    for key,controller in [('official',stock),('candidate',b.policy_session(policy))]:
        row[key],history=rollout(controller,spec,model,init,True)
        row[key]['phases']=phases(history[2],spec.leadin)
        row[key]['clearance']=clearance(spec,history[0])
        check_clearance(row[key])
    return spec.name,row

def job_meta(policy,seed,blocks):
    return dict(official_sha256=b.POLICY_SHA256,
                candidate_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
                seed=seed,blocks=blocks,runtime=b.runtime_version())

def summarize(doc,policy,seed=SEED,blocks=BLOCKS):
    """Rebuild the trial schedule and check every command before grouping."""
    specs=dict((s.name,(s,domain)) for s,domain in schedule(seed,blocks))
    if doc['meta']!=job_meta(policy,seed,blocks) or set(doc['trials'])!=set(specs):
        raise ValueError('Wrong approach policy, version or cases')
    cases=[]
    margins=any('clearance' in r[k] for r in doc['trials'].values() for k in ROLES)
    for name,(spec,domain) in specs.items():
        trial=doc['trials'][name]
        if (trial['domain']!=asdict(domain) or
                json.loads(json.dumps(trial['spec']))!=json.loads(json.dumps(asdict(spec)))):
            raise ValueError('Unexpected approach condition '+name)
        group,i,kind,axis=name.split('_')
        row=dict(case=name,condition=group,block=int(i),axis=axis,terrain=kind,
                 height_mm=round(spec.height*1000),distance_m=spec.start,slow_s=spec.leadin,
                 speed_m_s=spec.commands[1][1],**{k:trial['domain'][k] for k in
                        ('friction','mass','com','kp','kd','wheel','latency')})
        digest=hashlib.sha256(commands(spec).tobytes()).hexdigest()
        for k in ('official','candidate'):
            r=trial[k]
            if margins:
                if 'clearance' not in r:raise ValueError('Missing clearance for '+name)
                check_clearance(r)
                row.update({k+'_'+key:value for key,value in r['clearance'].items()})
            if (r['command_sha256']!=digest or type(r['clear'])!=bool or type(r['upright'])!=bool or
                    r['clear'] and not r['upright'] or len(r['per_joint_rms'])!=16 or
                    not np.isfinite(r['per_joint_rms']).all() or
                    not np.isclose(np.sqrt(np.mean(np.square(r['per_joint_rms']))),r['torque_rms'])):
                raise ValueError('Inconsistent obstacle comparison '+name)
            for metric in ('clear','upright','progress','peak_tilt_deg','gyro_rms','leg_delta_rms',
                           'torque_rms','torque_peak','total_abs_power_W'):
                if not np.isfinite(r[metric]):
                    raise ValueError('Non-finite result for '+name)
                row[k+'_'+metric]=r[metric]
        row['difference']=int(row['candidate_clear'])-int(row['official_clear'])
        cases.append(row)
    totals={}
    for key in ('all','nominal','perturbed',*AXES,*SHAPES):
        items=[r for r in cases if key in ('all',r['condition'],r['axis'],r['terrain'])]
        result=dict(n=len(items),lost=sum(r['difference']<0 for r in items),
                    gained=sum(r['difference']>0 for r in items))
        for role in ('official','candidate'):
            result[role]=dict(clear=sum(r[role+'_clear'] for r in items),
                              upright=sum(r[role+'_upright'] for r in items))
            for metric in ('peak_tilt_deg','gyro_rms','leg_delta_rms','torque_rms','torque_peak','total_abs_power_W'):
                result[role][metric]=float(np.mean([r[role+'_'+metric] for r in items]))
        totals[key]=result
    return totals,cases

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--blocks',type=int,default=BLOCKS)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    target=args.out/'summary.json'
    meta=job_meta(args.policy,args.seed,args.blocks)
    doc=dict(meta=meta,trials={})
    if args.resume and target.exists():
        doc=json.loads(target.read_text())
        if doc['meta']!=meta:
            raise ValueError('Different policy or approach parameters')
        doc['trials']={k:v for k,v in doc['trials'].items()
                       if all('phases' in v[role] for role in ROLES)}
    specs=list(schedule(args.seed,args.blocks))
    jobs=[(s,d,args.policy) for s,d in specs if s.name not in doc['trials']]
    def save():
        tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(doc,allow_nan=False)+'\n')
        tmp.replace(target)
    if jobs:
        with mp.get_context('fork').Pool(args.workers) as pool:
            for name,data in pool.imap_unordered(evaluate,jobs):
                doc['trials'][name]=data
                n=len(doc['trials'])
                if n%18==0:
                    print('paired',n,'/',len(specs),flush=True)
                    save()
    totals,cases=summarize(doc,args.policy,args.seed,args.blocks)
    paired_phases(doc,cases)
    doc['trials']={s.name:doc['trials'][s.name] for s,_ in specs}
    save()
    for k,stat in totals.items():
        print(k,stat['n'],stat['official']['clear'],stat['candidate']['clear'],
              'lost',stat['lost'],'gained',stat['gained'],'upright',
              stat['official']['upright'],stat['candidate']['upright'])

if __name__=='__main__':
    main()
