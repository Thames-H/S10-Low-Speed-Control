"""Paired, offline SDK challenge with simultaneous dynamics and timing changes.

All samples use one physical +0.05 command throughout the scored interval.
The scheduled effects are artificial stress cases. No robot, wall-clock
scheduler, DDS transport or measured motor temperature is involved.
"""
from dataclasses import asdict
from pathlib import Path
import argparse,csv,hashlib,io,json,multiprocessing as mp,os
import numpy as np
import mujoco as mj
import baseline as b
from s10.batch import Domain
from s10.motion import report
from s10.sdk_replay import lib,series
AXES=('x','y','yaw')
FIXED=('nominal','fixed4','fixed8','jitter','missed','stale')
CODE=['baseline.py','s10/batch.py','s10/sdk_replay.py','s10/motion.py',
      'sources/sdk-ort/manifest.json','sources/sdk-runner/manifest.json','sources/s10_policy_runner.hpp',
      'sources/standup_state.hpp','sources/rl_control_state.hpp',
      'sources/s10_interface.hpp','sources/mjcf/S10.xml','experiments/seat270.py']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(x):return (json.dumps(x,allow_nan=False,sort_keys=True)+'\n').encode()
def store(p,raw,verify):
    if p.exists() or verify:
        if p.read_bytes()!=raw:raise ValueError('Record changed '+str(p))
    else:
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb')as f:f.write(raw)
def policy(tag):
    if tag=='official':
        f=Path('sources/policy.onnx')
        if digest(f)!=b.POLICY_SHA256:raise ValueError('Unrecognized official policy')
    else:
        if not tag.isalnum():raise ValueError('Expected actor name only')
        f=Path('models')/(tag+'.onnx')
        if digest(f)!=json.loads(f.with_suffix('.json').read_bytes())['policy_sha256']:
            raise ValueError('Model and parameters differ')
    return f

def scenarios(n,seed):
    rng=np.random.default_rng(seed)
    f=lambda a,b:float(rng.uniform(a,b))
    rows={}
    for i in range(len(FIXED)+n):
        if i<len(FIXED):
            name=FIXED[i];dom=Domain();hold=5
            delay=(0,4,8,4,4,4)[i];kind=name if i>=3 else 'fixed'
        else:
            j=i-len(FIXED)
            name='mix_%03d'%j
            dom=Domain(friction=f(.68,1.15),mass=f(-.25,1.35),com=f(-.011,.011),solref=f(.90,1.12),
                       loss=f(0.,.024),arm=f(.0,.0006),leg_loss=f(.0,.096),leg_drag=f(.0,.057),
                       wheel_shape=('capsule'if j%4==3 else 'cylinder'))
            hold=int(rng.integers(4,9));delay=int(rng.integers(1,9))
            kind=('jitter','lost_pair','stale','both','fixed','missed')[j%6]
        rows[name]=dict(physics=asdict(dom),hold=hold,delay=delay,timing=kind,seed=seed+731*i)
    return rows

def packets(axis,case,seconds):
    raw=np.zeros((seconds*50,3),dtype='f')
    raw[:,axis]=np.float32(.05)/b.DDS_GAIN[axis]
    action=raw*b.DDS_GAIN
    np.testing.assert_allclose(action,np.eye(3)[axis:axis+1].repeat(len(raw),axis=0)*.05,rtol=0.,atol=1.e-7)
    s=np.zeros((len(raw),2),np.int32);t=case['timing'];s[:,0]=case['delay']
    if t!='fixed':
        rng=np.random.default_rng(case['seed'])
        s[:,0]=rng.integers(0,11,len(raw))
        if t not in ('jitter','missed','stale','lost_pair','both'):raise ValueError(t)
        if t!='jitter':
            for i,k in enumerate(range(13,len(raw)-25,87)):
                k+=int(rng.integers(0,21))
                s[k,1]=2 if t=='stale'or(t=='both'and i%2)else 1
                if t=='lost_pair':s[k+1,1]=1
    return raw,s

def summary(axis,case,seconds,z):
    raw,s=packets(axis,case,seconds);n=50*seconds
    shapes=dict(raw=(n,3),schedule=(n,2),warm=(201+50*case['hold'],5),pose=(n+1,5),speed=(n+1,16),
                square=(n,16),peak=(n,16),target=(n,2,16))
    if set(z)!=set(shapes):raise ValueError('Columns')
    for k,v in shapes.items():
        if z[k].shape!=v or not np.isfinite(z[k]).all():raise ValueError('Invalid '+k)
    np.testing.assert_array_equal(z['raw'],raw);np.testing.assert_array_equal(z['schedule'],s)
    skip=np.flatnonzero(s[:,1]==1)
    np.testing.assert_array_equal(z['target'][skip],z['target'][skip-1])
    if (z['square']<0).any()or (z['peak']**2+1.e-6<z['square']).any():raise ValueError('Effort bounds')
    p=z['pose']
    metric=report(np.arange(n+1)/50.,p[:,[0,1,3]],np.vstack((raw,raw[-1]))*b.DDS_GAIN,axis)
    body,world=b.displacement(p)
    np.testing.assert_allclose(metric['body_mean'],body.sum(0)/seconds,atol=1.e-10)
    np.testing.assert_allclose(metric['net_in_start_frame'],world,atol=1.e-10)
    trace=np.r_[0.,np.cumsum(body[:,axis])]
    np.testing.assert_allclose(metric['min_rolling_second'],(trace[50:]-trace[:-50]).min(),atol=1.e-10)
    legs=b.TO_POLICY[:12]
    sq=z['square']
    rms=np.sqrt(sq.mean(0))
    peak=z['peak'].max(0)
    group=np.vstack((np.zeros((1,16)),sq.cumsum(0)))
    metric.update(min_z=float(p[:,2].min()),max_tilt_deg=float(np.rad2deg(p[:,4].max())),
                  upright=bool(p[:,2].min()>.24 and p[:,4].max()<.65),
                  leg_delta_rms=float(np.sqrt((np.diff(z['speed'][:,legs].astype(float),axis=0)**2).mean())),
                  leg_speed_rms=float(np.sqrt(np.mean(z['speed'][:,legs].astype(float)**2))),
                  tilt_rms=float(np.sqrt(np.mean(p[:,4]**2))),rms=rms.tolist(),peak=peak.tolist(),
                  rolling={str(m//50):np.sqrt(((group[m:]-group[:-m])/m).max(0)).tolist()
                           for m in (50,250,500)if m<=n},
                  stale=int((s[:,1]==2).sum()),missed=len(skip),delay_mean_ms=float(s[:,0].mean()))
    return metric

def run(tag,axis,case,seconds):
    dom=Domain(**case['physics']);model=b.load_model(wheel_shape=dom.wheel_shape);dom.apply(model)
    raw,s=packets(axis,case,seconds)
    handle=lib.replay_start(os.fsencode(policy(tag)))
    if not handle:raise RuntimeError(lib.replay_error().decode())
    try:
        warm,_,pose,ctrl,tau,speed=series(model,handle,raw,case['hold'],'seated',.5,case['delay'],s)
    finally:lib.replay_close(handle)
    return dict(raw=raw,schedule=s,warm=warm,pose=pose,speed=speed,square=(tau**2).mean(1),
                peak=np.abs(tau).max(1),target=ctrl[:,(1,3)])

def paired(job):
    root,name,axis,case,seconds,tags,verify,replay=job
    stem=name+'-'+AXES[axis]
    dest=root/(stem+'.json')
    row={}
    for i,t in enumerate(tags):
        file=root/(stem+'-'+t+'.npz')
        if dest.exists() or verify:
            with np.load(file,allow_pickle=False)as z:buf=dict(z)
            if replay:
                actual=run(t,axis,case,seconds)
                for key in actual:np.testing.assert_array_equal(actual[key],buf[key],err_msg=str(file)+' '+key)
        else:
            buf=run(t,axis,case,seconds)
            raw=io.BytesIO();np.savez_compressed(raw,**buf)
            store(file,raw.getvalue(),False)
        anchor=(buf['warm'],buf['pose'][0],buf['speed'][0])
        if i:
            for x,y in zip(before,anchor):np.testing.assert_array_equal(x,y)
        else:before=anchor
        row[t]=dict(summary(axis,case,seconds,buf),file=file.name,sha256=digest(file))
    store(dest,data(row),verify)
    return stem,row

def table(rows,tags):
    out=io.StringIO();c=csv.writer(out,lineterminator='\n')
    c.writerow(['name','axis','actor','positive','upright','speed','first1','steady','min1','start_s','max_deviation_m',
                'entry_backslide','leg_delta_rms','tilt_rms','max_rms_Nm','max_peak_Nm','largest_rise_Nm','motor','largest_5s_rise_Nm',
                *[m+'_rms_delta_Nm'for m in b.NAMES]])
    for name in sorted(rows):
        d=rows[name];a=AXES.index(name.split('-')[-1]);ref=d['official']
        for t in tags:
            r=d[t]
            v=np.subtract(r['rms'],ref['rms'])
            delta=np.subtract(r['rolling']['5'],ref['rolling']['5'])
            c.writerow([name,AXES[a],t,int(r['signed_motion_positive']),int(r['upright']),
                        r['body_mean'][a],r['early_mean'][a],r['steady_mean'][a],r['min_rolling_second'],
                        r['rolling_start_s'],r['max_deviation_m'],r['entry_backslide'],r['leg_delta_rms'],r['tilt_rms'],
                        max(r['rms']),max(r['peak']),max(v),b.NAMES[int(v.argmax())],max(delta),*v])
    return out.getvalue().encode()

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--tags',nargs='+',required=True)
    cli.add_argument('--seconds',type=int,default=15)
    cli.add_argument('--count',type=int,default=18,help='Number of mixed settings in addition to six anchors')
    cli.add_argument('--seed',type=int,default=130171)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--replay',action='store_true',help='Also reproduce the SDK simulation from the source models')
    arg=cli.parse_args()
    tags=['official',*arg.tags];root=arg.out
    if len(set(tags))!=len(tags)or arg.count<0 or arg.seconds<10:cli.error('Invalid case settings')
    cases=scenarios(arg.count,arg.seed)
    plan=dict(cases=cases,actors={t:digest(policy(t))for t in tags},sdk=b.REV,mujoco=mj.__version__,
              inputs={k:digest(k)for k in CODE},seed=arg.seed,seconds=arg.seconds,axes=AXES,motors=b.NAMES)
    verify=arg.verify or arg.replay
    store(root/'plan.json',data(plan),verify)
    todo=[(root,k,a,v,arg.seconds,tags,verify,arg.replay)for k,v in cases.items()for a in range(3)]
    rows={}
    with mp.get_context('spawn').Pool(arg.workers)as group:
        for key,item in group.imap_unordered(paired,todo):
            if key in rows:raise ValueError('Duplicate result')
            rows[key]=item
            if len(rows)%3==0:print('SDK paired',len(rows),'of',len(todo),flush=True)
    store(root/'trials.csv',table(rows,tags),verify)
    print('Verified',len(rows)*len(tags),'offline SDK trials',digest(root/'trials.csv'))

if __name__=='__main__':main()
