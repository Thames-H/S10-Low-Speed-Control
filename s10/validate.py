"""Paired off-policy evaluation on conditions separate from the search domains."""
from dataclasses import asdict
from pathlib import Path
import argparse,csv,hashlib,json
import multiprocessing as mp
import numpy as np
from .batch import Domain,Starts
from .sensing import PROBES,Measured,metadata
import baseline as b

DOMAINS={
    'nominal':Domain(),
    'lower_grip':Domain(friction=.55),
    'higher_grip':Domain(friction=1.35),
    'extra_mass':Domain(mass=1.5),
    'com_left':Domain(com=.020),
    'com_right':Domain(com=-.020),
    'softer':Domain(kp=.87,kd=.92,wheel=.95),
    'stiffer':Domain(kp=1.10,kd=1.06,wheel=1.03),
    'delay':Domain(latency=6),
    'wheel_drag':Domain(loss=.06,arm=.0005),
    'imu_encoder':Domain(sensor=1.),
    'combined_a':Domain(mass=1.25,com=-.013,kp=.93,kd=.97,wheel=.91,latency=3,
                        friction=.68,loss=.04,arm=.0006,sensor=.8),
    'combined_b':Domain(mass=-.55,com=.012,kp=1.04,kd=1.01,wheel=1.07,latency=5,
                        friction=1.16,loss=.032,arm=.001,sensor=.6),
}
# The stock model defines neither dry nor viscous friction at the legs.
# Sweep them independently before layering the existing wheel and delay
# perturbations. The same physical model is used during the common start.
DRIVE={
    **{f'dry_{nm:g}':Domain(leg_loss=nm) for nm in (.025,.075,.15,.25,.40)},
    **{f'viscous_{d:g}':Domain(leg_drag=d) for d in (.05,.15,.30)},
    'combined_light':Domain(leg_loss=.075,leg_drag=.05,loss=.02),
    'combined_mid':Domain(leg_loss=.15,leg_drag=.15,loss=.04,latency=3),
    'combined_high':Domain(leg_loss=.25,leg_drag=.30,loss=.06,latency=5),
    'combined_perturbed':Domain(leg_loss=.15,leg_drag=.15,loss=.04,latency=3,friction=.72,
                               kp=.94,kd=.92,mass=.8,com=.01,sensor=.5),
}
AXES=('x','y','yaw')
def observe_noise(steps,level,seed):
    # Policy obs units. Do not perturb the command, unobserved wheel position,
    # or the exact action history stored by S10PolicyRunner.
    sigma=np.array([.01*.25]*3+[.003]*3+[0.]*3+[.003]*12+[0.]*4+[.035*.05]*16+[0.]*16)
    return (np.random.default_rng(seed).normal(size=(steps,57))*sigma[None,:]*level).astype('f')

def summarize(log,cmd):
    mean=log[:,:3].mean(0,dtype=float)
    steady=log[100:,:3].mean(0,dtype=float)
    std=log[100:,:3].std(0,dtype=float)
    rms=np.sqrt(log[:,12:28].mean(0,dtype=float))
    tilt=np.rad2deg(np.arcsin(np.minimum(1.,np.linalg.norm(log[:,4:6],axis=1))))
    fall=bool(tilt.max()>40. or log[:,3].min()<.26 or np.any(log[:,46]))
    axis=int(np.argmax(np.abs(cmd)))
    # Undo midpoint body rotations to reconstruct net travel in the
    # starting frame. Especially useful when a lateral step veers off.
    ds=np.asarray(log[:,:3],float)/50.
    yaw=np.cumsum(ds[:,2])
    xy=np.cumsum((ds[:,0]+1j*ds[:,1])*np.exp(1j*(yaw-.5*ds[:,2])))
    net=np.array([xy[-1].real,xy[-1].imag,yaw[-1]])
    dev=np.abs((xy.imag,xy.real,xy)[axis])
    per_second=ds[:len(ds)//50*50,axis].reshape(-1,50).sum(1)
    progress=np.r_[0.,np.cumsum(ds[:,axis])*np.sign(cmd[axis])]
    windows=progress[50:]-progress[:-50]
    start=progress[:151]
    backslide=np.maximum.accumulate(start)-start
    trough=int(backslide.argmax())
    peak=int(start[:trough+1].argmax())
    positive=bool(mean[axis]*cmd[axis]>0 and net[axis]*cmd[axis]>0 and not fall)
    return dict(velocity=mean.tolist(),steady=steady.tolist(),osc=std.tolist(),axis=AXES[axis],
                cmd=np.asarray(cmd).tolist(),direction=positive,net_in_start_frame=net.tolist(),
                max_deviation_m=float(dev.max()),max_abs_yaw_rad=float(abs(yaw).max()),
                early=log[:100,:3].mean(0,dtype=float).tolist(),late=log[-150:,:3].mean(0,dtype=float).tolist(),
                min_signed_sec=float((per_second*np.sign(cmd[axis])).min()) if len(per_second) else None,
                reverse_seconds=int((per_second*cmd[axis]<0.).sum()),
                min_signed_rolling_sec=float(windows.min()) if len(windows) else None,
                rolling_start_tick=int(windows.argmin()) if len(windows) else None,
                reverse_rolling_count=int((windows<0.).sum()),
                entry_3s_backslide=float(backslide[trough]),
                entry_3s_peak_tick=peak,entry_3s_trough_tick=trough,
                axis_response=float(mean[axis]),axis_error=abs(float(mean[axis]-cmd[axis])),
                torque_rms=float(np.sqrt(np.mean(rms**2))),max_joint_rms=float(rms.max()),
                torque_peak=float(log[:,10].max()),joint_rms=rms.tolist(),peak_tilt_deg=float(tilt.max()),
                rms_tilt_deg=float(np.sqrt(np.mean(tilt**2))),max_omega=float(np.linalg.norm(log[:,6:9],axis=1).max()),
                rms_gyro_xy=float(np.sqrt((log[:,6:8]**2).sum(1).mean())),min_height=float(log[:,3].min()),
                leg_speed_rms=float(np.sqrt(log[:,44].mean())),leg_delta_rms=float(np.sqrt((log[:,9]**2).mean())),
                action_delta_rms=float(np.sqrt((log[:,45]**2).mean())),mean_abs_power=float(log[:,11].mean()),
                fall=fall,solver_warning=bool(log[:,46].max()))

def compare(job):
    label,dom,cmds,seconds,settle,paths,seed=job
    starts=Starts([dom],settle=settle)
    sim=starts.batch([0],1)
    steps=seconds*50
    result=[]
    sessions=[(key,b.policy_session(path)) for key,path in paths.items()]
    normal=dom.floor_orientation()[1] if (dom.incline_x_deg or dom.incline_y_deg) else None
    for i,c in enumerate(cmds):
        if isinstance(seed,tuple):
            noise=observe_noise(steps,1.,seed[i])*np.float32(dom.sensor)
        else:
            noise=observe_noise(steps,dom.sensor,seed+i+1000)
        case=dict(domain=label,command=c,seconds=seconds,settle=settle)
        for key,session in sessions:
            perturb=Measured(PROBES[label]) if label in PROBES else None
            sim.reset()
            sim.obs[0,6:9]=c
            log=np.empty((steps,48),dtype=np.float32)
            for n in range(steps):
                obs=sim.obs if not dom.sensor else sim.obs+noise[n]
                if perturb is not None:obs=perturb(n,obs)
                a=session.run(None,{'obs':obs})[0]
                log[n]=sim.step(a)[0]
                if normal is not None:
                    log[n,3]=normal@sim.ds[0].qpos[:3]
            if not np.isfinite(log).all():raise ValueError((label,c,'nonfinite'))
            case[key]=summarize(log,c)
        result.append(case)
    return label,result

def jobs(args,paths):
    commands=[row.tolist() for row in np.eye(3)*.05]
    if args.mode in ('variation','drive'):
        for label,dom in (DOMAINS if args.mode=='variation' else DRIVE).items():
            yield (label,dom,commands,args.seconds,args.settle,paths,args.seed)
    elif args.mode=='incline':
        for axis in ('x','y'):
            for deg in (.5,-.5,1.,-1.,2.,-2.):
                dom=Domain(**{f'incline_{axis}_deg':deg})
                yield (f'grade_{axis}_{deg:+.1f}',dom,commands,args.seconds,args.settle,paths,args.seed)
    elif args.mode=='sensing':
        for label,probe in PROBES.items():
            yield (label,Domain(sensor=probe.noise),commands,args.seconds,args.settle,paths,args.seed)
    elif args.mode=='settle':
        for i in range(4,12):
            yield (f'start_{i}s',Domain(),commands,args.seconds,i,paths,args.seed)
    elif args.mode=='range':
        for mag in [-.08,-.05,-.025,.005,.012,.02,.025,.030,.040,.05,.055,.06,.075,.085,.10,.12,.14,.16,.18,.20,.30]:
            yield (f'{mag:+.3f}',Domain(),[row.tolist() for row in np.eye(3)*mag],args.seconds,args.settle,paths,args.seed)
    elif args.mode=='contact':
        for shape in ('cylinder','capsule','sphere'):
            for kg in (0.,1.5,3.):
                yield (f'{shape}_{kg}',Domain(wheel_shape=shape,mass=kg),commands,args.seconds,args.settle,paths,args.seed)
        for loss in (.1,.25,.4):
            yield (f'wheel_{loss}',Domain(loss=loss),commands,args.seconds,args.settle,paths,args.seed)
    elif args.mode=='listed':
        seen=set()
        for src in args.conditions:
            for tr in json.loads(src.read_text())['trials']:
                name=tr['label']
                if name in PROBES:raise ValueError('Reserved for policy-input tests '+name)
                if name in seen:raise ValueError('Duplicate condition '+name)
                seen.add(name)
                # Reproduce the development screen with the same sequence
                # for each axis and model, including its float32 scaling.
                yield (name,Domain(**tr['domain']),commands,args.seconds,tr['settle'],paths,(int(tr['seed']),)*3)
        if not seen:raise ValueError('Empty conditions file')
    elif args.mode=='random':
        rng=np.random.default_rng(args.seed)
        for i in range(args.count):
            dom=Domain(friction=rng.uniform(.58,1.28),mass=rng.uniform(-.6,1.45),
                       com=rng.uniform(-.02,.02),kp=rng.uniform(.90,1.09),kd=rng.uniform(.94,1.10),
                       wheel=rng.uniform(.92,1.08),latency=int(rng.integers(0,6)),
                       loss=rng.uniform(.0,.05),arm=rng.uniform(0,.00065),sensor=rng.uniform(.3,1.))
            yield (f'holdout_{i:03}',dom,commands,args.seconds,int(rng.integers(4,10)),paths,args.seed+11*i)
    else:raise ValueError(args.mode)
def save(folder,rows,meta):
    (folder/'summary.json').write_text(json.dumps(dict(meta=meta,cases=rows),indent=2,allow_nan=False)+'\n')
    with (folder/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        for n,r in enumerate(rows):
            for j,name in enumerate(meta['hashes']):
                keys=[k for k,value in r[name].items() if not isinstance(value,list)]
                if n==0 and j==0:writer.writerow(['domain','policy','setpoint','vx','vy','wz','std_vx','std_vy','std_wz',*keys])
                val=r[name]
                writer.writerow([r['domain'],name,r['command'][AXES.index(val['axis'])],*val['velocity'],*val['osc'],*[val[k] for k in keys]])
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--policy',type=Path,nargs='+',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--mode',choices=['variation','settle','range','random','contact','listed','sensing','incline','drive'],default='variation')
    ap.add_argument('--conditions',type=Path,nargs='+',help='JSON trials for listed development cases')
    ap.add_argument('--seed',type=int,default=7214)
    ap.add_argument('--count',type=int,default=25)
    ap.add_argument('--seconds',type=int,default=10)
    ap.add_argument('--settle',type=int,default=5)
    ap.add_argument('--skip-base',action='store_true')
    ap.add_argument('--resume',action='store_true',help='resume from complete, matching domain checkpoints')
    args=ap.parse_args()
    if bool(args.conditions)!=(args.mode=='listed'):ap.error('Use --conditions with --mode listed')
    if args.seconds<3:ap.error('need at least three seconds')
    paths={} if args.skip_base else {'official':b.POLICY}
    paths.update({p.stem:p for p in args.policy})
    if len(paths)!=len(args.policy)+int(not args.skip_base):
        raise ValueError('Use distinct policy file names')
    args.out.mkdir(parents=True,exist_ok=True)
    tasks=list(jobs(args,paths))
    meta=dict(mode=args.mode,seed=args.seed,hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
              domains={t[0]:asdict(t[1]) for t in tasks},joint_names=b.NAMES,
              direction='both body integral and net in initial frame agree with reference sign and no fall',
              noise_seeds={t[0]:list(t[-1]) if isinstance(t[-1],tuple) else [t[-1]+i+1000 for i in range(len(t[2]))] for t in tasks})
    if args.mode=='sensing':meta['sensing']=metadata()
    # Save a domain only after all axes and both sides have finished.
    # Never present an interrupted subset as a full paired evaluation.
    checkpoints=args.out/'.incomplete'
    checkpoints.mkdir(exist_ok=True)
    versions=dict(ort=b.runtime_version(),mj=b.mj.__version__,numpy=np.__version__)
    signature=dict(meta=meta,versions=versions,policies=list(paths),
                   schedule=[(t[0],t[2],t[3],t[4]) for t in tasks],
                   sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                       Path(__file__),Path(b.__file__),Path(__file__).with_name('batch.py'),
                       Path(__file__).with_name('sensing.py'),
                       Path('build/physics.so'))})
    run=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    done={}
    files={t[0]:checkpoints/f'{i:04}.json' for i,t in enumerate(tasks)}
    if len(files)!=len(tasks) or not tasks:raise ValueError('Need distinct test names')
    if args.resume:
        for name,f in files.items():
            if not f.exists():continue
            row=json.loads(f.read_text())
            if row['run']!=run or row['name']!=name or len(row['group'])!=3:
                raise ValueError('Stale checkpoint '+str(f))
            done[name]=row['group']
        print('Resuming with',len(done),'of',len(tasks),'domains complete',flush=True)
    elif any(checkpoints.glob('*.json')):
        raise ValueError('Use --resume or choose fresh output directory')
    with mp.get_context('fork').Pool(args.workers) as pool:
        for label,group in pool.imap_unordered(compare,[t for t in tasks if t[0] not in done]):
            f=files[label]
            temp=f.with_suffix('.part')
            temp.write_text(json.dumps(dict(run=run,name=label,group=group),allow_nan=False))
            temp.replace(f)
            done[label]=group
            for key in paths:
                print(label,key,'response',*(round(g[key]['axis_response'],5) for g in group),
                      'tilt',round(max(g[key]['peak_tilt_deg'] for g in group),2),
                      'rms',*(round(g[key]['torque_rms'],3) for g in group),flush=True)
    rows=[row for label in files for row in done[label]]
    save(args.out,rows,meta)
    for f in files.values():f.unlink()
    if not any(checkpoints.iterdir()):checkpoints.rmdir()
if __name__=='__main__':main()
