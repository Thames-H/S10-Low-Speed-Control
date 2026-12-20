"""Identical-command MuJoCo rollouts, including transitions and obstacles."""
import argparse
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib
import json
import math
import multiprocessing as mp
import numpy as np
import mujoco as mj
import baseline as b
from .batch import prepare,Domain,Batch
from .terrain import obstacle

@dataclass(frozen=True)
class Trial:
    name:str
    # Each segment is duration, longitudinal, lateral and yaw velocity.
    commands:tuple
    terrain:str='flat'
    height:float=0.
    start:float=1.4
    leadin:float=0.

class Initial:
    def __init__(self,m,d,o,domain,decimation):
        self.m=[m];self.starts=[d];self.obs=o.reshape(1,-1)
        self.configs=domain.config().reshape(1,4)
        self.decimation=decimation

def commands(spec):
    return np.concatenate([np.tile(np.asarray(cmd,dtype='f'),(int(round(t*50)),1))
                           for t,*cmd in spec.commands])

def transfers():
    """Approach after a low-speed sidestep or spin, with identical inputs.

    The two controllers can reach the obstacle on different lines and
    headings. Report these separately from a straight nominal approach.
    """
    for name,cmd in [('sidestep',(0.,.05,0.)),('afterturn',(0.,0.,.05))]:
        for duration in (2,5):
            for kind in ('step','stairs','beam'):
                for mm in (40,60,75):
                    yield Trial(f'{name}_{duration}s_{kind}_{mm:03}mm',
                                ((duration,*cmd),(7.,.85,0.,0.)),kind,mm/1000.,1.4,duration)

PHASES=(80,115,147,180,213,236,260,287,318)
OFFSET_SEED=914758

def timing():
    """Development timings at the difficult 75 mm height, excluding 2 and 5 s."""
    for prefix,cmd in [('y',(0.,.05,0.)),('yaw',(0.,0.,.05))]:
        for ticks in PHASES:
            for kind in ('step','stairs','beam'):
                yield Trial(f'timing_{prefix}_{ticks:03}t_{kind}_075mm',
                    ((ticks/50.,*cmd),(7.,.85,0.,0.)),kind,.075,1.4,ticks/50.)

def recheck():
    """Preselected development cases at two extra approach distances.

    Include the difficult 284-tick turn before the four risers. Keep all
    five switch times for both axes, avoiding selection by outcome.
    """
    for cm in (130,151):
        for count in (91,142,215,252,284):
            for prefix,cmd in [('y',(0.,.05,0.)),('yaw',(0.,0.,.05))]:
                for kind in ('step','stairs','beam'):
                    yield Trial(f'recheck_{prefix}_{count:03}t_{cm}cm_{kind}_075mm',
                        ((count/50.,*cmd),(7.,.85,0.,0.)),kind,.075,cm/100.,count/50.)

def spacing():
    """Change approach distance and switching time together. Keep speed fixed."""
    rng=np.random.default_rng(OFFSET_SEED)
    pool=sorted(set(range(80,321))-set(PHASES)-{100,250})
    ticks=rng.choice(pool,6,replace=False).tolist()
    distances=rng.integers(1270,1571,size=len(ticks)).tolist()
    for index,(count,mm) in enumerate(zip(ticks,distances)):
        for prefix,cmd in [('y',(0.,.05,0.)),('yaw',(0.,0.,.05))]:
            for kind in ('step','stairs','beam'):
                yield Trial(f'spacing_{prefix}_{index}_{kind}_075mm',
                    ((count/50.,*cmd),(7.,.85,0.,0.)),kind,.075,mm*.001,count/50.)

def schedule(dense=False):
    s=[Trial('step_'+str(cm),((6.,.85,0.,0.),),'step',cm/100) for cm in (4,8,12,16,20,23)]
    s+=[Trial('stairs_'+str(cm),((7.,.85,0.,0.),),'stairs',cm/100) for cm in (5,9,13)]
    s+=[Trial('beam_'+str(cm),((6.,.85,0.,0.),),'beam',cm/100) for cm in (5,10,15)]
    # Here state at first contact may differ because the low-speed branch
    # was active during approach. Evaluate these separately.
    s+=[Trial('approach_'+str(cm),((2.,.05,0.,0.),(6.,.85,0.,0.)),'step',cm/100,1.4,2.)
        for cm in (4,8,12,16,20,23)]
    s+=[Trial('sequence',((3.,.65,0.,0.),(2.,.35,.25,0.),(2.,.20,0.,.46),
                    (2.,.42,-.27,0.),(3.,.85,0.,0.),(2.,0.,0.,0.))),
        Trial('switch',((3.,.05,0.,0.),(3.,0.,.05,0.),(3.,0.,0.,.05),(2.,0.,0.,0.),
                        (3.,0.,-.05,0.),(3.,-.05,0.,0.),(3.,0.,0.,-.05),(3.,0.,0.,0.))),
        Trial('sdk_ramp',((16.,.85,0.,0.),),'track')]
    if dense:
        # Bracket the height boundary and vary the approach velocity.
        for kind,heights in [('step',(45,50,55,60,65,70,75)),
                             ('beam',(40,55,60,65,70,75,80)),
                             ('stairs',(40,45,55,60,65,70,75,80))]:
            for mm in heights:
                s.append(Trial(f'{kind}_{mm:03}mm',((7.,.85,0.,0.),),kind,mm/1000.))
        for mm in (45,50,55,60,65,70,75):
            s.append(Trial(f'approach_{mm:03}mm',((2.,.05,0.,0.),(6.,.85,0.,0.)),
                           'step',mm/1000.,1.4,2.))
        for speed in (.60,1.10):
            for kind in ('step','stairs','beam'):
                for cm in (4,6,8):
                    s.append(Trial(f'{kind}_{cm}_v{int(speed*100)}',((7.,speed,0.,0.),),kind,cm/100))
    return s

def rollout(sess,spec,m,init,trace=False,*,boxes=None):
    sim=Batch(init,[0],1)
    d=sim.ds[0]
    cmds=commands(spec)
    state=np.empty((len(cmds)+1,m.nq))
    ctrl=np.empty((len(cmds),16),'f')
    out=np.empty((len(cmds),48),'f')
    if boxes is not None and boxes.shape!=(len(cmds),init.decimation,4):
        raise ValueError('Need a force sample for every wheel at every integration step')
    state[0]=d.qpos
    for k,cmd in enumerate(cmds):
        sim.obs[0,6:9]=cmd
        act=sess.run(['actions'],{'obs':sim.obs})[0]
        ctrl[k]=act[0]
        out[k]=sim.step(act,boxes=None if boxes is None else boxes[k:k+1])[0]
        state[k+1]=d.qpos
    if not (np.isfinite(out).all() and np.isfinite(state).all() and np.isfinite(ctrl).all()) or np.any(out[:,46]):
        raise RuntimeError(f'Bad solver state for {spec.name}')
    profile=np.array([b.pose(row) for row in state])
    level=profile[:,2];tilt=np.rad2deg(profile[:,4])
    upright=bool(np.max(tilt)<45 and np.min(level)>.235)
    terrain=spec.terrain
    is_course=terrain=='track'
    idx=1 if is_course else 0
    # Rear pair must clear the last riser and the base must stay up for
    # the final second. The test uses a wide platform to avoid edge effects.
    limit=spec.start+.48+(.96 if terrain=='stairs' else 0.)
    if is_course:limit=6.25
    goal_z=spec.height*(4 if terrain=='stairs' else 1)
    if is_course:goal_z=.47
    if terrain=='beam':goal_z=0.
    success=bool(upright and np.min(profile[-50:,idx])>=limit and
                 np.max(abs(profile[:,1-idx]))<2.5 and np.min(level[-50:])>goal_z+.25)
    if terrain=='flat':success=None
    contact=np.flatnonzero(profile[:,idx]>(1.92 if is_course else spec.start)-.27)
    result=dict(clear=success,upright=upright,end_xyz=state[-1,:3].tolist(),
                progress=float(profile[-1,idx]-profile[0,idx]),z_min=float(level.min()),z_max=float(level.max()),
                first_contact_region_s=float(contact[0]/50) if len(contact) else None,
                peak_tilt_deg=float(np.max(tilt)),rms_tilt_deg=float(np.sqrt(np.mean(tilt**2))),
                body_mean=out[:,:3].mean(0,dtype=float).tolist(),
                gyro_rms=float(np.sqrt(np.mean(np.sum(out[:,6:8]**2,1)))),
                torque_rms=float(np.sqrt(out[:,12:28].mean(dtype=float))),
                per_joint_rms=np.sqrt(out[:,12:28].mean(0,dtype=float)).tolist(),
                torque_peak=float(out[:,10].max()),leg_delta_rms=float(np.sqrt(np.mean(out[:,9]**2))),
                total_abs_power_W=float(out[:,11].mean()),command_sha256=hashlib.sha256(cmds.tobytes()).hexdigest(),
                state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                action_sha256=hashlib.sha256(ctrl.tobytes()).hexdigest())
    if spec.name=='switch':
        segments=[]
        i=0
        for t,*c in spec.commands:
            j=i+int(t*50)
            interval=out[i:j]
            segments.append(dict(command=c,body_mean=interval[:,:3].mean(0).tolist(),
                                 final_second=interval[-50:,:3].mean(0).tolist(),peak=float(interval[:,10].max()),
                                 rms=float(np.sqrt(interval[:,12:28].mean()))))
            i=j
        result['segments']=segments
    return result,(state,ctrl,out,cmds) if trace else None

def run(job):
    spec,weights,folder,save=job
    if spec.terrain=='track':
        m=b.load_model('track')
        scene='track'
        heading=math.pi/2+.09
    else:
        m=obstacle(spec.height,spec.terrain,spec.start) if spec.terrain!='flat' else b.load_model()
        scene='flat';heading=0.
    dom=Domain()
    factory=b.policy_session(b.POLICY)
    d,o=prepare(m,factory,dom,scene=scene,heading=heading)
    start=Initial(m,d,o,dom,20)
    obj=dict(spec=asdict(spec),heading=heading)
    for key,session in [('official',factory),('candidate',b.policy_session(weights) if weights else None)]:
        if not session:continue
        obj[key],data=rollout(session,spec,m,start,save)
        if save:
            state,ctrl,log,cmd=data
            np.savez_compressed(folder/f'{spec.name}-{key}.npz',qpos=state,actions=ctrl,metrics=log,cmd=cmd)
    if weights:
        a,c=obj['official'],obj['candidate']
        obj['exact_state']=a['state_sha256']==c['state_sha256']
        obj['exact_action']=a['action_sha256']==c['action_sha256']
    (folder/f'{spec.name}.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    return spec.name,obj
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--policy',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--only',nargs='*')
    ap.add_argument('--trace',action='store_true')
    ap.add_argument('--dense',action='store_true')
    ap.add_argument('--transfers',choices=('add','only'))
    ap.add_argument('--timing',action='store_true',help='include nine additional switch timings')
    ap.add_argument('--recheck',action='store_true',help='repeat development approaches at 1.30 and 1.51 m')
    ap.add_argument('--spacing',action='store_true',help='include shifted approach distances and switch timings')
    a=ap.parse_args()
    bank=[] if a.transfers=='only' else schedule(a.dense)
    if a.transfers:bank.extend(transfers())
    if a.timing:bank.extend(timing())
    if a.recheck:bank.extend(recheck())
    if a.spacing:bank.extend(spacing())
    specs=[s for s in bank if not a.only or s.name in a.only]
    if a.only and set(a.only)!=set(s.name for s in specs):ap.error('unknown trial')
    a.out.mkdir(parents=True,exist_ok=True)
    summary={}
    jobs=[(s,a.policy,a.out,a.trace) for s in specs]
    with mp.get_context('fork').Pool(a.workers) as pool:
        for name,obj in pool.imap_unordered(run,jobs):
            summary[name]=obj
            print(name,*[(k,obj[k]['clear'],round(obj[k]['progress'],2),round(obj[k]['peak_tilt_deg'],1)) for k in
                         ('official','candidate') if k in obj],obj.get('exact_state'),flush=True)
    for s in specs:
        if a.policy and s.name!='switch' and not s.leadin:
            if not (summary[s.name]['exact_state'] and summary[s.name]['exact_action']):
                raise RuntimeError(f'Unexpected factory branch change in {s.name}')
    meta=dict(official_sha256=b.POLICY_SHA256,runtime=b.runtime_version(),dense=a.dense,transfers=a.transfers,
              timing=a.timing,recheck=a.recheck,spacing=a.spacing,offset_seed=OFFSET_SEED if a.spacing else None,
              candidate_sha256=hashlib.sha256(a.policy.read_bytes()).hexdigest() if a.policy else None)
    (a.out/'summary.json').write_text(json.dumps(dict(meta=meta,trials=summary),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
