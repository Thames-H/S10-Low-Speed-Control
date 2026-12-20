"""Supplemental, offline SDK command profiles with matched seated starts.

Only the step is a constant +0.05 trial. The other probes help distinguish
a startup problem, a scaling change and sensitivity to a brief zero command.
The real DDS transport and timing of any specific handset are not modelled.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import baseline as b
from .motion import path as local_path

AXES=('x','y','yaw')
PROFILES=('step','ramp','rounded','dither','interrupt')
TIMED=('jitter','missed','stale')
EVENTS=(7,52,131,207,208,311,425,500,566)
ACTORS=('official','candidate')
HZ=50
HOLD=500
REST=150
DELAY=5


def timing(profile):
    """Shared deterministic fixture, independent of policy and axis."""
    if profile not in TIMED:raise ValueError('expected timing profile')
    plan=np.zeros((HOLD+REST,2),np.int16)
    plan[:,0]=np.random.default_rng(7721).integers(0,11,len(plan))
    plan[list(EVENTS),1]=TIMED.index(profile)
    return plan


def inputs(axis,profile):
    if profile not in PROFILES+TIMED or axis not in (0,1,2):
        raise ValueError('unknown axis or input profile')
    demand=np.float32(.05)/b.DDS_GAIN[axis]
    center=np.full(HOLD,demand,dtype='f')
    transition=0
    if profile=='ramp':
        transition=HZ
        ramp=np.arange(1,HZ+1,dtype='f')*(demand/HZ)
        center=np.r_[ramp,center,ramp[::-1]].astype('f')
    if profile=='rounded':
        center.fill(np.rint(demand*127)/127)
    if profile=='dither':
        center[::]=np.where(np.arange(HOLD)//5%2,demand*1.04,demand*.96)
    if profile=='interrupt':
        for start,length in ((100,1),(250,2),(400,5)):
            center[start:start+length]=0.
    packet=np.zeros((len(center)+REST,3),dtype='f')
    packet[:len(center),axis]=center
    return packet,transition


def describe(axis,profile,data):
    raw,start=inputs(axis,profile)
    n=len(raw)
    arrays={'raw':(n,3),'pose':(n+1,5),'speed':(n+1,16),'target':(n,2,16),
            'squared':(n,16),'peak':(n,16),'warm':(451,5)}
    for key,shape in arrays.items():
        x=data[key]
        if x.shape!=shape or not np.isfinite(x).all():
            raise ValueError('incomplete profile '+key)
    np.testing.assert_array_equal(data['raw'],raw)
    schedule=timing(profile) if profile in TIMED else None
    if schedule is not None:
        np.testing.assert_array_equal(data['schedule'],schedule)
        skipped=np.flatnonzero(schedule[:,1]==1)
        np.testing.assert_array_equal(data['target'][skipped],data['target'][skipped-1])
    if (data['squared'].min()<0 or data['peak'].min()<0
            or (data['squared']>data['peak']**2+1.e-9).any()):
        raise ValueError('invalid torque summary')
    poses=data['pose']
    stop=n-REST
    bdy,world=local_path(poses[start:start+HOLD+1][:,[0,1,3]])
    _,rest=local_path(poses[stop:][:,[0,1,3]])
    _,approach=local_path(poses[start+HOLD:][:,[0,1,3]])
    sec=np.diff(bdy[::HZ,axis])
    active=slice(start,start+HOLD)
    legs=np.arange(16)%4!=3
    delta=np.diff(data['speed'].astype(float)[:,legs],axis=0)
    mean=bdy[-1]/(HOLD/HZ)
    result=dict(mean=mean.tolist(),net=world[-1].tolist(),
            first_s=bdy[HZ].tolist(),positive_s=int((sec>0.).sum()),min_1s=float(sec.min()),
            input_mean=(raw[active]*b.DDS_GAIN).mean(0,dtype=float).tolist(),
            stop_slip_m=float(np.linalg.norm(rest[:,:2],axis=1).max()),
            stop_yaw_rad=float(np.abs(rest[:,2]).max()),
            end_from_release=approach[-1].tolist(),
            tilt_deg=float(np.rad2deg(poses[:,4].max())),min_z=float(poses[:,2].min()),
            positive=bool(mean[axis]>0 and world[-1,axis]>0),
            leg_speed_delta=float(np.sqrt(np.mean(delta[active]**2))),
            leg_speed_delta_max=float(np.abs(delta).max()),
            joint_rms=np.sqrt(data['squared'][active].mean(0)).tolist(),
            all_joint_rms=np.sqrt(data['squared'].mean(0)).tolist(),
            peak_Nm=float(data['peak'].max()))
    if schedule is not None:
        result.update(delay_mean_ms=float(schedule[:,0].mean()),
                      missed_ticks=int(np.sum(schedule[:,1]==1)),
                      stale_samples=int(np.sum(schedule[:,1]==2)))
    return result


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def simulate(job):
    from .sdk_replay import lib,series
    axis,profile,policy,folder=job
    label=AXES[axis]+'_'+profile
    raw,_=inputs(axis,profile)
    schedule=timing(profile) if profile in TIMED else None
    m=b.load_model()
    result={}
    for actor,weights in zip(ACTORS,(b.POLICY,policy)):
        handle=lib.replay_start(os.fsencode(weights))
        if not handle:raise RuntimeError(lib.replay_error().decode())
        try:
            warm,_,pose,commands,tau,speed=series(m,handle,raw,5,'seated',.5,DELAY,schedule)
        finally:lib.replay_close(handle)
        if actor=='official':first=(warm.copy(),pose[0].copy(),speed[0].copy())
        else:
            for x,y in zip(first,(warm,pose[0],speed[0])):np.testing.assert_array_equal(x,y)
        packet=dict(raw=raw,pose=pose,speed=speed,warm=warm,target=commands[:,(1,3)],
                    squared=(tau**2).mean(1),peak=np.abs(tau).max(1))
        if schedule is not None:packet['schedule']=schedule
        f=folder/(label+'-'+actor+'.npz')
        row=describe(axis,profile,packet)
        np.savez_compressed(f,**packet)
        result[actor]=dict(row,trace_sha256=digest(f))
    return label,result


def checked(folder,identity,require_timing=False):
    doc=json.loads((folder/'summary.json').read_text())
    if (doc['official']!=b.POLICY_SHA256 or doc['candidate']!=identity or doc['delay_ms']!=DELAY
            or doc['sdk']!=b.REV or doc['onnxruntime']!='1.22.0' or doc['hz']!=HZ):
        raise ValueError('inconsistent SDK profile metadata')
    cases=doc['cases']
    if 'schedule' in doc:
        if doc['schedule']!={'seed':7721,'range_ms':[0,10],'events':list(EVENTS)}:
            raise ValueError('inconsistent timing metadata')
        order=PROFILES+TIMED
    elif require_timing:raise ValueError('missing timing probes')
    else:order=PROFILES
    if len(cases)!=len(AXES)*len(order):raise ValueError('incomplete SDK profiles')
    for axis,name in enumerate(AXES):
        for profile in order:
            label=name+'_'+profile
            for actor in ACTORS:
                f=folder/(label+'-'+actor+'.npz')
                with np.load(f,allow_pickle=False) as raw:
                    data={k:raw[k] for k in raw.files}
                found=describe(axis,profile,data)
                expected=cases[label][actor]
                if digest(f)!=expected['trace_sha256']:raise ValueError('changed profile '+label)
                for k,v in found.items():np.testing.assert_allclose(v,expected[k],atol=1.e-9,rtol=1.e-9)
                start=(data['warm'],data['speed'][0],data['pose'][0])
                if actor=='official':initial=start
                else:
                    for x,y in zip(start,initial):np.testing.assert_array_equal(x,y)
    return doc


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policy',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if args.workers<1:ap.error('need positive worker count')
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(a,p,args.policy,args.out) for p in PROFILES+TIMED for a in range(3)]
    result=dict(candidate=digest(args.policy),official=b.POLICY_SHA256,
                schedule=dict(seed=7721,range_ms=[0,10],events=list(EVENTS)),
                delay_ms=DELAY,hz=HZ,sdk=b.REV,onnxruntime='1.22.0',cases={})
    with mp.get_context('fork').Pool(min(len(jobs),args.workers)) as pool:
        for key,pair in pool.imap(simulate,jobs):
            result['cases'][key]=pair
            row=pair['candidate']
            print(key,np.round(row['mean'],5),row['positive_s'],round(row['stop_slip_m'],5),
                  round(row['tilt_deg'],2),flush=True)
    (args.out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    checked(args.out,result['candidate'],True)


if __name__=='__main__':main()
