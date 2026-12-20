"""Paired stop/restart experiments with repeated, single-axis commands.

Each independent run alternates five nonzero commands and five stops. Do
not reset simulation, action history or robot heading inside a run.
"""
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing as mp

import numpy as np
import baseline as b
from .motion import path, report
from .protocol import Trial, commands, run
from .validate import AXES, summarize

ON=(5,10)
OFF=3
COUNT=5
ACTORS=('official','candidate')


def schedule():
    for on in ON:
        for axis,name in enumerate(AXES):
            vector=(.05*np.eye(3)[axis]).tolist()
            cmd=((on,*vector),(OFF,0.,0.,0.))*COUNT
            yield on,axis,Trial(f'{name}_{on}s',cmd)


def analyze(data,base,spec,on,axis):
    """Recompute per-pulse and rest metrics from raw poses and solver logs."""
    q,ctrl,cmd,h=(data[k] for k in ('qpos','actions','cmd','metrics'))
    rows=commands(spec)
    np.testing.assert_array_equal(cmd,rows)
    for a,label in [(q,'state'),(ctrl,'action'),(cmd,'command')]:
        if hashlib.sha256(a.tobytes()).hexdigest()!=base[label+'_sha256']:
            raise ValueError(f'{spec.name} inconsistent {label} trace')
    if (len(q)!=len(h)+1 or h.shape!=(len(rows),48) or ctrl.shape!=(len(rows),16)
            or not all(np.isfinite(a).all() for a in (q,h,ctrl)) or h[:,46].any()):
        raise ValueError(f'Bad trajectory for {spec.name}')
    pose=np.array([b.pose(x) for x in q])[:,[0,1,3]]
    body,_=path(pose)
    np.testing.assert_allclose(np.diff(body,axis=0)*50.,h[:,:3],rtol=2.e-6,atol=2.e-7)
    def effort(x):return np.sqrt(x[:,12:28].mean(0,dtype=float)).tolist()
    np.testing.assert_allclose(effort(h),base['per_joint_rms'],rtol=1.e-10)
    active=[]
    pause=[]
    for i in range(COUNT):
        start=i*(on+OFF)*50
        end=start+on*50
        finish=end+OFF*50
        obs=h[start:end]
        x=report(np.arange(len(obs)+1)/50.,pose[start:end+1],cmd[start:end],axis)
        state=summarize(obs,cmd[start])
        np.testing.assert_allclose(x['body_mean'],state['velocity'],atol=1.e-7)
        good=x['signed_motion_positive'] and not state['fall']
        active.append(dict(ok=good,mean=x['body_mean'],steady=x['steady_mean'],
            early=x['early_mean'],net=x['net_in_start_frame'],reverse=x['max_reverse_excursion'],
            positive_seconds=x['positive_seconds'],deviation_m=x['max_deviation_m'],
            peak_tilt=state['peak_tilt_deg'],leg_delta=state['leg_delta_rms'],
            gyro=state['rms_gyro_xy'],joint_rms=effort(obs),peak=state['torque_peak']))
        rest=h[end:finish]
        stopped,world=path(pose[end:finish+1])
        pause.append(dict(slip_m=float(np.linalg.norm(world[:,:2],axis=1).max()),
            yaw_rad=float(np.abs(world[:,2]).max()),net=world[-1].tolist(),
            final_second=(stopped[-1]-stopped[-51]).tolist(),joint_rms=effort(rest)))
    main=[a['mean'][axis] for a in active]
    return dict(active=active,pause=pause,correct=sum(int(x['ok']) for x in active),
        upright=base['upright'],peak_tilt=base['peak_tilt_deg'],peak=base['torque_peak'],
        mean=float(np.mean(main)),slowest=min(main),fastest=max(main),
        slip=max(x['slip_m'] for x in pause),yaw=max(x['yaw_rad'] for x in pause),
        last=np.abs([x['final_second'] for x in pause]).max(0).tolist(),
        rms=effort(h),trace_hash=hashlib.sha256(h.tobytes()).hexdigest())


def evaluate(folder,trial,spec,on,axis):
    if trial['spec']['name']!=spec.name:raise ValueError('Wrong trial')
    out={}
    for side in ACTORS:
        with np.load(folder/f'{spec.name}-{side}.npz',allow_pickle=False) as data:
            q0=data['qpos'][0]
            if side=='candidate':np.testing.assert_array_equal(first,q0)
            else:first=q0
            out[side]=analyze(data,trial[side],spec,on,axis)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    if args.workers<1:p.error('Use at least one worker')
    args.out.mkdir(exist_ok=True,parents=True)
    meta=dict(official_sha256=b.POLICY_SHA256,
              policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
              joint_names=b.NAMES,runtime=b.runtime_version(),hz=50,on=ON,off=OFF,count=COUNT)
    jobs=[(spec,args.policy,args.out,True) for _,_,spec in schedule()]
    with mp.get_context('fork').Pool(min(len(jobs),args.workers)) as pool:
        trials=dict(pool.imap_unordered(run,jobs))
    items={}
    for on,axis,spec in schedule():
        pair=evaluate(args.out,trials[spec.name],spec,on,axis)
        items[spec.name]=pair
        for key,y in pair.items():
            print(spec.name,key,y['correct'],'/',COUNT,
                np.round([r['mean'][axis] for r in y['active']],5),
                'stop',round(y['slip'],5),'yaw',round(y['yaw'],5),flush=True)
    data=dict(meta=meta,items=items)
    (args.out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
