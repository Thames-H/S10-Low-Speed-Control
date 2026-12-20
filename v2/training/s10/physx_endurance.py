"""Pair the two controller placements in a prolonged PhysX replay.

This is an offline read of fixed-policy runs from s10.physx --endurance.
The recorded actuator effort columns have policy order, not motor order.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import baseline as b
from .physx_check import paired_slots,digest

AXES=('x','y','yaw')
HZ=50


def series(h,anchor,order,axis,width):
    """Recompute speeds and transverse offsets using fixed, nonoverlapping bins."""
    h=np.asarray(h,dtype=np.float64)
    anchor=np.asarray(anchor,dtype=np.float64)
    if (h.ndim!=2 or h.shape[1]!=30 or len(h)<1000 or len(h)%500 or anchor.shape!=(4,)
            or sorted(order)!=list(range(16)) or axis not in (0,1,2)
            or not np.isfinite(h).all() or not np.isfinite(anchor).all() or not np.isfinite(width)
            or width<3 or h[:,10:26].min()<0 or h[:,27].min()<0):
        raise ValueError('invalid endurance trajectory')
    # Allow margin for all four wheels. A trace that reached the edge
    # cannot serve as a test on an unbroken floor.
    margin=.5*width-np.abs(np.vstack((anchor[:2],h[:,3:5]))).max()
    if margin<.65:raise ValueError('insufficient surface around trajectory')
    rate=h[:,axis].reshape(-1,HZ).mean(1)
    course=(h[:,3]-anchor[0]+1j*(h[:,4]-anchor[1]))*np.exp(-1j*anchor[3])
    net=np.array([course[-1].real,course[-1].imag,h[:,2].sum()/HZ])
    transverse=(np.abs(course.imag),np.abs(course.real),np.abs(course))[axis]
    # The compact path is for display. The extreme displacement and all
    # velocity, load and pass statistics continue to use every 50 Hz sample.
    yaw=h[:,2].cumsum()/HZ
    track=np.column_stack([100*course.real,100*course.imag,np.rad2deg(yaw)])
    track=np.vstack([np.zeros((1,3)),track[9::10]])
    ten=h[:,:3].reshape(-1,10*HZ,3).mean(1)
    rms=np.sqrt(h[:,10:26].mean(0))[order]
    load=np.sqrt(h[:,10:26].reshape(-1,10*HZ,16).mean(1))[:,order]
    upright=bool(h[:,5].min()>.26 and np.degrees(h[:,6]).max()<40.)
    return dict(body=h[:,:3].mean(0).tolist(),net=net.tolist(),
        correct=bool(rate.mean()>0 and net[axis]>0 and upright),upright=upright,
        first=float(rate[:10].mean()),last=float(rate[-10:].mean()),
        min_1s=float(rate.min()),n_positive=int((rate>0).sum()),
        n_half=int((rate>.025).sum()),min_10s=float(ten[:,axis].min()),
        max_off_m=float(transverse.max()),margin_m=float(margin),
        tilt_deg=float(np.degrees(h[:,6]).max()),min_z=float(h[:,5].min()),
        rate_sd=float(h[:,axis].std()),gyro=float(np.sqrt(np.mean((h[:,7:9]**2).sum(1)))),
        dv=float(np.sqrt(h[:,27].mean())),peak_Nm=float(h[:,26].max()),rms=rms.tolist(),
        intervals=ten.tolist(),interval_loads=load.tolist(),
        track_cm_deg=np.round(track,4).tolist(),peak_off_s=float((1+np.argmax(transverse))/HZ))


def read(folder,policy,rank,swapped):
    files=[folder/f'{prefix}-{rank}.{ext}' for prefix,ext in
           [('validation','json'),('traces','npz'),('actions','npz')]]
    hashes={p.name:digest(p) for p in files}
    detail=json.loads(files[0].read_text())
    contact=('capsule','cylinder')[rank]
    check=json.loads((folder/'replay.json').read_text())['checks'][rank]
    actors=['official',policy.stem]
    if swapped:actors.reverse()
    T=detail['seconds'];n=detail['variations']
    floor=detail.get('endurance_floor_m',0.)
    start=np.asarray(detail.get('initial',[]))
    if (start.shape!=(2,n,4,2) or not np.isfinite(start).all() or
            (start[...,0]<.35).any() or (start[...,0]>.5).any() or (start[...,1]>.25).any()):
        raise ValueError('Unstable initialization during the zero command')
    widths=[1.48+.17*T]+([15.98] if T==120 else [])
    if (check['source_sha256']!=hashes or check['contact']!=contact
            or detail['contact']!=contact or detail['rank']!=rank or detail['dt']!=.001
            or detail['hold']!=5 or detail['floor']!='local' or not detail['aligned']
            or abs(detail['total_mass']-18.987425)>.01 or detail['swapped_slots']!=swapped
            or detail['hashes'][policy.stem]!=digest(policy) or not any(abs(floor-w)<1.e-6 for w in widths)
            or detail['robot_joint_order']!=[b.NAMES[j] for j in b.TO_POLICY]
            or n<1 or T<20 or T%10 or list(detail['cases'])!=actors):
        raise ValueError('inconsistent endurance run '+str(folder))
    for actor,identity in [('official',b.POLICY_SHA256),(policy.stem,digest(policy))]:
        replay=check['replay'][actor]
        expected=HZ*T*4+5*T*(n-1)*3
        if (replay['sha256']!=identity or replay['frames']!=expected
                or not 0<=replay['max_abs']<=.003):
            raise ValueError('wrong endurance action replay')
    with np.load(files[1],allow_pickle=False) as f:
        vals=f['data'];origin=f['anchor']
        if (f['policies'].tolist()!=actors or f['cases'].tolist()!=['idle',*AXES]
                or vals.shape!=(T*HZ,2,n,4,30) or origin.shape!=(2,n,4,4)
                or not np.isfinite(vals).all() or not np.isfinite(origin).all()):
            raise ValueError('missing sustained trials')
    return detail,vals,origin,check


def analyze(first,second,policy,rank,rows,blocks):
    meta,a,x,ca=read(first,policy,rank,False)
    meta2,z,y,cz=read(second,policy,rank,True)
    if meta['endurance_floor_m']!=meta2['endurance_floor_m']:raise ValueError('Mismatched local floors')
    slots=[]
    checks=paired_slots(first,second,policy,rank,slots)
    order=[meta['robot_joint_order'].index(j) for j in b.NAMES]
    T=meta['seconds'];n=meta['variations']
    out=dict(contact=meta['contact'],seconds=T,variations=n,seed=meta['seed'],floor_m=meta['endurance_floor_m'],
             max_start_offset_m=checks['max_start_offset_m'],max_input_difference=checks['max_input_difference'],
             replay_frames=sum(c['replay'][k]['frames'] for c in (ca,cz) for k in ['official',policy.stem]),
             max_abs=max(c['replay'][k]['max_abs'] for c in (ca,cz) for k in ['official',policy.stem]),
             axes={})
    for i,key in enumerate(AXES):
        cases=[]
        for block in range(2):
            for j in range(n):
                pair=[series(h[:,block,j,i+1],q[block,j,i+1],order,i,meta['endurance_floor_m'])
                      for h,q in [(a,x),(z,y)]]
                if block:pair.reverse()
                ref,candidate=pair
                matched=slots[(i*2+block)*n+j]
                if (matched['axis'],matched['variation'],matched['block'])!=(key,j,block):
                    raise ValueError('incorrect scene correspondence')
                for actor,r in zip(('official','candidate'),pair):
                    np.testing.assert_allclose(matched[actor+'_speed'],r['body'][i],atol=1.e-7)
                delta=np.subtract(candidate['rms'],ref['rms'])
                np.testing.assert_allclose(delta,[matched[k+'_delta_Nm'] for k in b.NAMES],atol=1.e-6)
                k=int(delta.argmax())
                tag=dict(contact=meta['contact'],axis=key,block=block,variation=j)
                brief=dict(tag,worst_joint=b.NAMES[k],rise_Nm=float(delta[k]),
                           increases=int((delta>0).sum()),intervals=[])
                for actor,r in zip(('official','candidate'),pair):
                    rec=dict(tag,model=actor,seconds=T,world_x_m=matched['world_x_m'],world_y_m=matched['world_y_m'],
                             mean_speed=r['body'][i],vx=r['body'][0],vy=r['body'][1],wz=r['body'][2],
                             net_x_m=r['net'][0],net_y_m=r['net'][1],net_yaw_rad=r['net'][2])
                    rec.update({p:v for p,v in r.items() if not isinstance(v,list)})
                    rec.update(dict(zip(b.NAMES,r['rms'])))
                    rows.append(rec)
                    brief[actor]={k:v for k,v in r.items() if k not in ('intervals','interval_loads','rms')}
                for s,(v,w,u,t) in enumerate(zip(ref['intervals'],candidate['intervals'],
                                                ref['interval_loads'],candidate['interval_loads'])):
                    change=np.subtract(t,u);k=int(change.argmax())
                    item=dict(begin_s=s*10,end_s=(s+1)*10,official_speed=v[i],candidate_speed=w[i],
                        worst_joint=b.NAMES[k],worst_delta_Nm=float(change[k]))
                    blocks.append(dict(tag,**item,**dict(zip(b.NAMES,change.tolist()))))
                    brief['intervals'].append(item)
                cases.append(brief)
        out['axes'][key]=cases
    return out


def report(first,second,policy,rows,blocks):
    results=[analyze(first,second,policy,k,rows,blocks) for k in (0,1)]
    for key in ('seconds','variations','seed','floor_m'):
        if results[0][key]!=results[1][key]:raise ValueError('mismatched tire conditions')
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first',type=Path,required=True)
    p.add_argument('--swapped',type=Path,required=True)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    rows=[];blocks=[]
    data=report(args.first,args.swapped,args.policy,rows,blocks)
    args.out.mkdir(parents=True,exist_ok=True)
    for key,lines in [('endurance',rows),('endurance_windows',blocks)]:
        with (args.out/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(lines[0]))
            writer.writeheader()
            writer.writerows(lines)
    (args.out/'endurance.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    for run in data:
        for key,cases in run['axes'].items():
            print(run['contact'],key,sum(r['candidate']['correct'] for r in cases),'of',len(cases),
                  'lowest 10 s',round(min(r['candidate']['min_10s'] for r in cases),6))


if __name__=='__main__':main()
