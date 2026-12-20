"""Measure one physical single-axis command from independent planar pose logs.

The columns are time_s, x_m, y_m, yaw_rad, linear_x, linear_y, angular_yaw.
Include the command interval only, including the start and end poses. Poses
are in one fixed world frame. Use external measurements on a real robot.
No robot API or data transport is used. Samples must resolve yaw wrapping.
"""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np

AXES=('linear_x','linear_y','angular_yaw')
FIELDS=('time_s','x_m','y_m','yaw_rad',*AXES)

def load(file):
    with Path(file).open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames)!=len(set(reader.fieldnames)) or set(FIELDS)-set(reader.fieldnames):
            raise ValueError(f'Missing or duplicate columns in {file}')
        a=np.asarray([[float(row[k]) for k in FIELDS] for row in reader],float)
    if len(a)<3 or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0.):
        raise ValueError('Expected finite samples with strictly increasing time')
    return a[:,0]-a[0,0],a[:,1:4],a[:,4:7]

def path(pose):
    # Rotate each displacement into the instantaneous body frame. A body
    # rotating on a circle can have small final translation but a wide arc.
    xy=pose[:,0]+1j*pose[:,1]
    yaw=np.unwrap(pose[:,2])
    base=np.diff(xy)*np.exp(-.5j*(yaw[1:]+yaw[:-1]))
    world=(xy-xy[0])*np.exp(-1j*yaw[0])
    yaw-=yaw[0]
    physical=np.column_stack([world.real,world.imag,yaw])
    motion=np.column_stack([np.r_[0.,base.real.cumsum()],np.r_[0.,base.imag.cumsum()],yaw])
    return motion,physical

def progress_windows(t,progress):
    """Directed increments for irregular recordings with linear interpolation."""
    end=min(3.,float(t[-1]))
    when=np.r_[t[t<end],end]
    entry=np.interp(when,t,progress)
    drops=np.maximum.accumulate(entry)-entry
    trough=int(drops.argmax())
    peak=int(entry[:trough+1].argmax())
    info=dict(entry_window_s=end,entry_backslide=float(drops[trough]),
              entry_peak_s=float(when[peak]),entry_trough_s=float(when[trough]))
    if t[-1]>=1.:
        # The increment is piecewise linear. Its minimum occurs when
        # either endpoint meets a sample, including the last partial bin.
        limit=t[-1]-1.
        candidates=np.unique(np.r_[0.,t[t<=limit],t[t>=1.]-1.,limit])
        delta=np.interp(candidates+1.,t,progress)-np.interp(candidates,t,progress)
        i=int(delta.argmin())
        info.update(min_rolling_second=float(delta[i]),rolling_start_s=float(candidates[i]))
    return info

def report(t,pose,commands,axis):
    target=np.eye(3)[axis]*.05
    if not np.allclose(commands,target[None,:],rtol=0.,atol=1.e-7):
        raise ValueError('Use one physical +0.05 command only with both other components zero')
    motion,s=path(pose)
    def at(k):return np.array([np.interp(k,t,c) for c in motion.T])
    mean=motion[-1]/t[-1]
    steady_start=min(2.,t[-1]*.5)
    steady=(motion[-1]-at(steady_start))/(t[-1]-steady_start)
    initial=min(1.,t[-1])
    progress=motion[:,axis]
    cross=s[:,1-axis] if axis in (0,1) else np.linalg.norm(s[:,:2],axis=1)
    reach=np.flatnonzero(progress>=.01)
    result=dict(axis=AXES[axis],target=target.tolist(),seconds=float(t[-1]),poses=len(t),
                largest_gap_s=float(np.diff(t).max()),body_mean=mean.tolist(),net_in_start_frame=s[-1].tolist(),
                first_s=min(1.,float(t[-1])),early_mean=(at(initial)/initial).tolist(),
                steady_from_s=float(steady_start),steady_mean=steady.tolist(),
                main_fraction=float(mean[axis]/target[axis]),
                max_deviation_m=float(np.abs(cross).max()),max_abs_yaw_rad=float(abs(s[:,2]).max()),
                max_reverse_excursion=float(max(0.,-progress.min())),
                first_0p01_s=None if not len(reach) else float(t[reach[0]]),
                max_planar_radius_m=float(np.linalg.norm(s[:,:2],axis=1).max()),
                signed_motion_positive=bool(mean[axis]>0 and s[-1,axis]>0))
    result.update(progress_windows(t,progress))
    if t[-1]>=1.:
        # Non-overlapping full-second intervals are diagnostics. Do not use
        # the length of a noisy path as evidence of directed motion.
        one=np.diff(np.interp(np.arange(int(t[-1]+1.e-8)+1),t,progress))
        result.update(one_second_increments=one.tolist(),positive_seconds=int((one>0).sum()))
    return result
def idle_report(t,pose,commands):
    if not np.allclose(commands,0.,rtol=0.,atol=1.e-7):
        raise ValueError('Expected a separate zero-command interval')
    motion,world=path(pose)
    return dict(seconds=float(t[-1]),poses=len(t),largest_gap_s=float(np.diff(t).max()),
                body_mean=(motion[-1]/t[-1]).tolist(),net_in_start_frame=world[-1].tolist(),
                max_planar_radius_m=float(np.linalg.norm(world[:,:2],axis=1).max()),
                max_abs_yaw_rad=float(abs(world[:,2]).max()))

def relative_to_idle(moving,idle):
    if abs(moving['seconds']-idle['seconds'])>1.e-6:
        raise ValueError('Use the same time window for the idle and command records')
    return {field:(np.asarray(moving[field])-np.asarray(idle[field])).tolist()
            for field in ('body_mean','net_in_start_frame')}

def analyze(file,axis,idle=None):
    out=report(*load(file),axis)
    out['source_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
    if idle is not None:
        zero=idle_report(*load(idle))
        zero['source_sha256']=hashlib.sha256(idle.read_bytes()).hexdigest()
        out.update(idle=zero,difference_from_idle=relative_to_idle(out,zero))
    return out

def compare(official,candidate,axis,official_idle=None,candidate_idle=None):
    if (official_idle is None)!=(candidate_idle is None):
        raise ValueError('Supply both idle records or leave both out')
    doc=dict(official=analyze(official,axis,official_idle),
             candidate=analyze(candidate,axis,candidate_idle))
    if abs(doc['official']['seconds']-doc['candidate']['seconds'])>1.e-6:
        raise ValueError('Please provide equal command durations')
    return doc

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template',type=Path)
    p.add_argument('--axis',choices=AXES)
    p.add_argument('--official',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--official-idle',type=Path,help='matching zero command trial')
    p.add_argument('--candidate-idle',type=Path,help='matching zero command trial')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.template:
        args.template.parent.mkdir(exist_ok=True,parents=True)
        with args.template.open('x',newline='') as f:csv.writer(f).writerow(FIELDS)
        return
    if not all((args.axis,args.official,args.candidate,args.out)):
        p.error('Specify --template or --axis, --official, --candidate, --out')
    doc=compare(args.official,args.candidate,AXES.index(args.axis),args.official_idle,args.candidate_idle)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(doc,allow_nan=False,indent=2)+'\n')
    for k,r in doc.items():print(k,np.round(r['body_mean'],6),'net',np.round(r['net_in_start_frame'],6))
if __name__=='__main__':main()
