"""Simulate a 50 Hz, single-inference control loop, including measured delay.

Software-only experiment on flat terrain. Measure one local sdk.tick call
at a time, apply the motor packet at completion (rounded up to the next
physics millisecond), hold the previous packet while busy, and skip
releases that arrive while an earlier call is outstanding. Do not queue
stale frames. Add a fixed synthetic transfer cost to each inference.
Delays do not include MuJoCo integration or SDK warmup. Verify each
trajectory by replaying the exact measured schedule with the other
inference backend. This is a scheduling experiment, not a robot log.
"""
import os, time, json, argparse, csv, io, multiprocessing as mp, platform
from pathlib import Path
import numpy as np
import baseline as b
from s10 import sdk_replay as sdk
from .replay938 import load_module, sha

RAW={name:np.asarray(command/b.DDS_GAIN,'f')for name,command in b.cases(False)
         if name in ('physical_x','physical_y','physical_yaw')}
RAW['raw_y']=np.array([0.,.05,0.],'f')
def guard(ok,msg):
    if not ok:raise ValueError(msg)

def sample(ns,extra):
    guard(ns>=0 and extra>=0,'negative delay')
    return (int(ns)+999999)//1000000+extra

def init(options):
    global library,model,settings
    settings=options
    reference=sdk.lib
    fast=load_module(options.folder,options.policy)
    library={'sdk':(reference,os.fsencode(options.policy)),
             'native':(fast,sha(options.policy).encode())}
    model=b.load_model('flat')

def execute(backend,run):
    lib,key=library[backend]
    old=sdk.lib
    ptr=lib.replay_start(key)
    if not ptr:raise RuntimeError(lib.replay_error().decode())
    try:
        sdk.lib=lib
        return run(ptr)
    finally:
        lib.replay_close(ptr)
        sdk.lib=old

def episode(ptr,axis,extra,steps,wall=None,initial=4):
    m=model;command=RAW[axis]
    d,prev,warm,after=sdk.warmup(m,ptr,5,'seated',.5,initial)
    stamp0=d.time
    z=np.zeros(steps,np.int64)
    poses=np.empty((steps+1,5))
    tau=np.empty((steps,20,16))
    speeds=np.empty((steps+1,16),'f')
    calls=z.copy();elapsed=z.copy();start=z.copy();apply=z.copy()
    action=np.empty((steps,5,16),'f')
    apply[:]=-1;elapsed[:]=-1
    pending=None
    complete=-1
    for n in range(steps):
        now=n*20
        poses[n]=b.pose(d.qpos)
        speeds[n]=d.qvel[6:22]
        if pending is None:
            packet=sdk.publish(d,command)
            before=time.perf_counter_ns()
            pending=sdk.tick(ptr,packet,True,d.time)
            dt=time.perf_counter_ns()-before
            if wall is not None:dt=int(wall[n])
            calls[n]=1;elapsed[n]=dt
            complete=now+sample(dt,extra)
            start[n]=complete
        else:
            guard(complete>now,'scheduler hold')
            guard(wall is None or wall[n]==-1,'release sequence changed')
            start[n]=-1
        wait=min(20,complete-now)
        if wait:sdk.step(m,d,prev,wait,tau[n,:wait])
        if complete<=now+20:
            prev=pending;pending=None
            apply[n]=complete
            if wait<20:sdk.step(m,d,prev,20-wait,tau[n,wait:])
        action[n]=prev
    poses[-1]=b.pose(d.qpos)
    speeds[-1]=d.qvel[6:22]
    guard(abs((d.time-stamp0)-steps*.02)<1.e-7,'physics time')
    guard(not d.warning.number.any(),'solver warning')
    rows=dict(poses=poses,torque=tau,commands=action,speeds=speeds,elapsed=elapsed,finish=start,
              apply=apply,calls=calls,warmup=np.asarray(warm),raw=command)
    guard(all(np.isfinite(v).all()for v in rows.values()),'non-finite episode')
    return rows

def compare(left,right):
    guard(left.keys()==right.keys(),'array names')
    for k,x in left.items():
        y=right[k]
        guard(x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),'changed '+k)

def check_constant(axis,delay,steps,actor):
    fixed=np.full(steps,delay*1000000,np.int64)
    mine=execute(actor,lambda h:episode(h,axis,0,steps,wall=fixed,initial=delay))
    stock=execute(actor,lambda h:sdk.series(model,h,np.tile(RAW[axis],(steps,1)),5,'seated',.5,delay))
    keys=['warmup','poses','commands','torque','speeds']
    compare({k:mine[k] for k in keys},dict(zip(keys,[stock[0],*stock[2:]])))
    return delay,axis,actor,steps

def report(key,axis,extra,trial,backend,s):
    ns=s['elapsed'];size=len(ns)
    guard(np.array_equal(ns>=0,s['calls'].astype(bool)),'inference mask')
    idx=np.flatnonzero(ns>=0)
    latency=ns[idx]/1.e6
    due=idx*20+np.ceil(latency).astype(np.int64)+extra
    guard(np.array_equal(due,s['finish'][idx]),'completion record')
    expected=np.r_[0,(due[:-1]+19)//20]
    expected[1:]=np.maximum(idx[:-1]+1,expected[1:])
    guard(np.array_equal(idx,expected),'missing or queued releases')
    guard(np.array_equal(due[due<=size*20],s['apply'][s['apply']>=0]),'action times')
    num=int((due<=size*20).sum())
    p=s['poses'];body,_=b.displacement(p)
    target=b.DDS_GAIN*RAW[axis];i=int(target.argmax())
    distance=body[:,i].cumsum()
    c=np.r_[0.,distance]
    def slow(ticks):return float((c[ticks:]-c[:-ticks]).min()/(ticks*.02))
    def roll(z):return float(np.max(np.maximum.accumulate(z)-z))
    grid=(p[:,0]-p[0,0]+1j*(p[:,1]-p[0,1]))*np.exp(-1j*p[0,3])
    dev=abs(grid.imag)if i==0 else abs(grid.real)if i==1 else abs(grid)
    turn=np.unwrap(p[:,3])-p[0,3]
    return dict(case=key,axis=axis,extra_ms=extra,trial=trial,backend=backend,
            seconds=size*.02,releases=size,computed=len(idx),applied=num,
            skipped=size-len(idx),missed=int((latency+extra>20.).sum()),
            mean_ms=float(latency.mean()),p95_ms=float(np.quantile(latency,.95)),
            max_ms=float(latency.max()),hz=num/(size*.02),
            achieved=float(distance[-1]/(size*.02)),min_1s=slow(50),min_200ms=slow(10),
            max_retreat=roll(c),max_deviation_m=float(dev.max()),
            max_yaw_deg=float(np.rad2deg(abs(turn).max())),tilt_deg=float(np.rad2deg(p[:,4].max())),
            min_z=float(p[:,2].min()),rms_Nm=float(np.sqrt(np.mean(s['torque']**2))),
            peak_Nm=float(abs(s['torque']).max()))

def work(item):
    idx,key,axis,extra,trial,backend,steps=item
    file=settings.out/'records'/(key+'.npz')
    if settings.verify:
        with np.load(file,allow_pickle=False)as z:data={k:z[k] for k in z}
    else:
        data=execute(backend,lambda h:episode(h,axis,extra,steps))
    if not settings.verify or idx in settings.replay:
        other='native' if backend=='sdk' else 'sdk'
        check=execute(other,lambda h:episode(h,axis,extra,steps,wall=data['elapsed']))
        compare(data,check)
    guard(data['poses'].shape==(steps+1,5),'pose layout')
    guard(data['torque'].shape==(steps,20,16),'motor layout')
    guard(np.array_equal(data['raw'],RAW[axis]),'command changed')
    row=report(key,axis,extra,trial,backend,data)
    if not settings.verify:
        with file.open('xb')as stream:np.savez_compressed(stream,**data)
    row['sha256']=sha(file)
    return idx,row

def emit(file,content,verify):
    if verify:guard(file.read_text()==content,'changed '+str(file))
    else:
        with file.open('x')as f:f.write(content)
def checkpoint(task):return check_constant(*task)

def main(a):
    guard(3<=a.seconds<=120 and 1<=a.repeat<=100 and a.workers>=1,'options')
    guard(len(set(a.axes))==len(a.axes) and len(set(a.extra))==len(a.extra),'duplicate profile')
    guard(all(0<=v<=20 for v in a.extra),'extra')
    tic=time.monotonic();steps=50*a.seconds
    dst=a.out
    if not a.verify:(dst/'records').mkdir(parents=True,exist_ok=False)
    order=[]
    gen=np.random.default_rng(a.seed)
    for j in range(a.repeat):
        chunk=[]
        for axis in a.axes:
            for extra in a.extra:
                for backend in ['sdk','native']:
                    key=f'{axis}-{extra:02d}-{j:02d}-{backend}'
                    chunk.append((key,axis,extra,j,backend,steps))
        gen.shuffle(chunk);order.extend(chunk)
    items=[(n,*params)for n,params in enumerate(order)]
    guard(all(0<=i<len(items)for i in a.replay),'replay indices')
    plan=dict(order=items,seed=a.seed,seconds=a.seconds,initial_delay=4,cycles_per_second=50,
              command={k:RAW[k].tolist()for k in a.axes},policy=sha(a.policy),
              code=sha(Path(__file__)),sdk_replay=sha(Path(sdk.__file__)),
              robot=sha(Path('sources/mjcf/S10.xml')),runtime=sha(Path('build/replay.so')),
              compiled=sha(a.folder/'s10fast.so'),play=sha(a.folder/'play.so'),
              system=platform.machine(),physics=sdk.mj.__version__)
    emit(dst/'schedule.json',json.dumps(plan,sort_keys=True,indent=2)+'\n',a.verify)
    raw={}
    with mp.get_context('spawn').Pool(a.workers,initializer=init,initargs=(a,)) as pool:
        if not a.verify:
            checks=[('physical_y',d,150,'native')for d in [0,4,8,19]]
            passed=list(pool.imap_unordered(checkpoint,checks))
            print('fixed latency cross-checks',sorted(passed),flush=True)
        for idx,row in pool.imap_unordered(work,items):
            raw[idx]=row
            if not a.verify or idx in a.replay:print(idx,row['case'],row['computed'],row['skipped'],
             np.round([row['max_ms'],row['hz'],row['achieved']*1000.,row['min_1s']*1000.,
             row['max_deviation_m']*1000.,row['tilt_deg']],3),round(time.monotonic()-tic,1),flush=True)
    guard(set(raw)==set(range(len(items))),'missing cases')
    names={p.stem for p in (dst/'records').glob('*.npz')}
    guard(names=={q['case']for q in raw.values()},'record set')
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(raw[0]),lineterminator='\n')
    w.writeheader();w.writerows(raw[i]for i in sorted(raw))
    emit(dst/'results.csv',buf.getvalue(),a.verify)
    print('records',len(items),'elapsed',round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('out',type=Path);a.add_argument('--policy',type=Path,required=True)
    a.add_argument('--folder',type=Path,required=True)
    a.add_argument('--workers',type=int,default=3)
    a.add_argument('--seconds',type=int,default=12)
    a.add_argument('--axes',nargs='+',choices=list(RAW),default=list(RAW))
    a.add_argument('--repeat',type=int,default=4)
    a.add_argument('--extra',type=int,nargs='+',default=[0,4,8])
    a.add_argument('--seed',type=int,default=218157)
    a.add_argument('--verify',action='store_true')
    a.add_argument('--replay',nargs='*',type=int,default=[])
    main(a.parse_args())
