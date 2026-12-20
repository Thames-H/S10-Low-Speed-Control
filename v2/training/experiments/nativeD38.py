"""Parallel development runs for single-axis yaw parameter vectors.

Use the same noisy standing starts as the ONNX tuning trials. Four full
ONNX models from those trials serve as calibration anchors. The physical
SDK bench and fresh full-model tests remain separate.
"""
from pathlib import Path
import argparse,csv,hashlib,io,json,multiprocessing as mp,time
import numpy as np
import baseline as b
from s10.validate import Domain,Starts,summarize,observe_noise
from .trial356 import draw

P=Path('experiments')
COMMANDS=dict(y=[0.,.05,0.],slow=[0.,.025,0.],x=[.05,0.,0.],yaw=[0.,0.,.05])
from .native613 import Engine
from s10.control import KEYS,param_table
import torch

def inputs(a):
    if a.seconds!=20 or a.axes!=['yaw'] or a.stride!=1:raise ValueError('yaw protocol')
    paths={'official':Path('sources/policy.onnx')}
    if sha(paths['official'])!=b.POLICY_SHA256:raise ValueError('reference hash')
    compiled=P/('stage'+a.engine)/(a.engine+'a')
    sources={str(f):sha(f)for f in [P/'native613.py',Path('build/native613.so'),compiled/'model.so',
        Path('s10/control.py'),P/'trial356.py',Path('s10/batch.py'),Path(__file__)]}
    for tag in a.tags:
        label,key=tag.lstrip('@').split(':')
        if tag in paths:raise ValueError('same tag twice')
        ix=int(key)
        from s10.control import PIVOT_BEGIN,TRACK_START
        if not label.isalnum() or len(label)<4:raise ValueError('bank label')
        f=P/('stage'+label[:3])/(label+'.json')
        plan=json.loads(f.read_bytes())
        names=plan['keys']
        order=list(KEYS[:TRACK_START])+list(KEYS[PIVOT_BEGIN:])
        if names!=list(KEYS)and names!=order[:len(names)]:raise ValueError(f)
        row=plan['options'][ix];u=row['values']
        assert row['axis']==2 and len(u)==len(names)
        sources[str(f)]=sha(f)
        v=param_table()[4].numpy().copy()
        v[[KEYS.index(k)for k in names]]=np.asarray(u,'f')
        paths[tag]=v
    cases=draw(a.seed,a.blocks,a.seconds)
    if a.limit:cases=cases[:a.limit]
    tasks=[(t,'yaw') for t in cases]
    if a.anchors:
        plan=json.loads((a.anchors/'plan.json').read_bytes())
        if plan['cases'][:len(cases)]!=cases or plan['order']!=['official','sb75af','sc11af','sc11bf','sc11cf']:raise ValueError('anchor protocol')
        assert a.tags[:4]==['b82o:1','b82o:4','b82o:3','b82o:5']
        sources[str(a.anchors/'plan.json')]=sha(a.anchors/'plan.json')
        for case in cases[:a.repeat]:
            f=a.anchors/'traces'/(case['label']+'-yaw.npz')
            sources[str(f)]=sha(f)
    meta=dict(protocol='development only',engine=a.engine,axes=a.axes,seed=a.seed,blocks=a.blocks,
        seconds=a.seconds,stride=1,rate=50,commands=COMMANDS,cases=cases,code=sources,
        trials=len(tasks),order=list(paths),names=list(b.NAMES))
    return paths,tasks,meta

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def document(v):return (json.dumps(v,sort_keys=True,allow_nan=False,indent=1)+'\n').encode()
def csvdata(records):
    out=io.StringIO()
    w=csv.DictWriter(out,list(records[0]),lineterminator='\n')
    w.writeheader();w.writerows(records)
    return out.getvalue().encode()
def write(file,data,verify):
    if verify:
        if file.read_bytes()!=data:raise ValueError('Mismatch: '+str(file))
    else:
        with file.open('xb')as f:f.write(data)

def init(paths,settings):
    global models,a,engine,official
    models=paths;a=settings
    engine=Engine(P/('stage'+a.engine)/(a.engine+'a'))
    official=b.policy_session(paths['official'])

def episode(case,key):
    d=Domain(**case['domain'])
    sim=Starts([d],settle=case['settle']).batch([0],1)
    n=a.seconds*50
    noise=observe_noise(n,1.,case['seed'])*np.float32(d.sensor)
    normal=d.floor_orientation()[1] if d.incline_x_deg or d.incline_y_deg else None
    h=np.empty((len(models),n,48),'f')
    start=None
    for i,path in enumerate(models.values()):
        session=engine if i else official
        sim.reset();sim.obs[0,6:9]=COMMANDS[key]
        if start is None:start=sim.obs.copy()
        else:np.testing.assert_array_equal(sim.obs,start)
        for j in range(n):
            feed={'obs':sim.obs+noise[j]}
            if i:feed['par']=path[None]
            action=session.run(None,feed)[0]
            h[i,j]=sim.step(action)[0]
            if normal is not None:h[i,j,3]=normal@sim.ds[0].qpos[:3]
    return h,start,noise

def process(job):
    index,(case,key)=job
    dest=a.out/'traces'/(case['label']+'-'+key+'.npz')
    if a.verify:
        with np.load(dest,allow_pickle=False)as z:
            h=z['h'];obs=z['obs'];noise=z['noise']
        if index in a.replay:
            for u,v in zip(episode(case,key),(h,obs,noise)):np.testing.assert_array_equal(u,v)
    else:
        h,obs,noise=episode(case,key)
        with dest.open('xb')as f:np.savez_compressed(f,h=h,obs=obs,noise=noise)
    n=a.seconds*50
    if a.anchors and index<a.repeat:
        with np.load(a.anchors/'traces'/dest.name)as old:
            for k,arr in [('obs',obs),('noise',noise),('h',h[:5])]:
                np.testing.assert_array_equal(arr,old[k],err_msg=f'{case["label"]} {k}')
    if h.shape!=(len(models),n,48)or h.dtype!='f'or not np.isfinite(h).all():raise ValueError(dest)
    np.testing.assert_array_equal(obs[0,6:9],np.asarray(COMMANDS[key],'f'))
    np.testing.assert_array_equal(noise,observe_noise(n,1.,case['seed'])*np.float32(case['domain']['sensor']))
    rows=[]
    for i,tag in enumerate(models):
        log=h[i];cmd=COMMANDS[key];u=summarize(log,cmd);axis=int(np.argmax(cmd))
        y=log[:,axis].astype(float)
        c=np.r_[0.,y.cumsum()]
        w=(c[10:]-c[:-10])*.1
        # Combine the direction test with upright posture and valid physics.
        r=dict(trial=index,block=case['block'],scene=case['label'],kind=case['kind'],command=key,
            tag=tag,direction=int(u['direction']),fall=int(u['fall']),warning=int(u['solver_warning']),
            speed=u['axis_response'],mae=u['axis_error'],early=u['early'][axis],net=u['net_in_start_frame'][axis],
            min1=u['min_signed_rolling_sec'],min200=w.min(),min20=y.min(),negative20=int((y<0).sum()),
            retreat=float(.02*(np.maximum.accumulate(c)-c).max()),drift=u['max_deviation_m'],
            yaw=np.rad2deg(u['max_abs_yaw_rad']),sd=u['osc'][axis],gyro=u['rms_gyro_xy'],
            dv=u['leg_delta_rms'],power=u['mean_abs_power'],rms=u['torque_rms'],peak=u['torque_peak'],
            tilt=u['peak_tilt_deg'],**dict(zip(b.NAMES,u['joint_rms'])))
        r['direction']=int(r['direction'] and not r['warning'])
        tau2=log[:,12:28].astype(float)
        def rms(s):return np.sqrt(np.maximum(0.,tau2[s].mean(0)))
        np.testing.assert_allclose(rms(slice(None)),u['joint_rms'],atol=1.e-5,rtol=1.e-5)
        b0=rms(slice(None,100));b1=rms(slice(100,None))
        peak5=np.vstack([np.zeros(16),tau2.cumsum(0)])
        h5=np.sqrt(np.maximum((peak5[250:]-peak5[:-250])/250.,0.)).max(0)
        r.update(max5_fr=h5[7],max5_hr=h5[12],fr2=b0[7],hr2=b0[12],fr_after=b1[7],hr_after=b1[12],
            first200=w[:100].min(),late200=w[100:].min(),n200=int((w<=0.).sum()),
            seconds_at_min=float(w.argmin())*.02)
        rows.append(r)
    return index,(rows,dest.name,sha(dest))

def report(data,models,axes):
    summary=[];joints=[]
    for key in axes:
        for i,tag in enumerate(models):
            rows=[x for x in data if x['command']==key and x['tag']==tag]
            def v(k):return np.array([q[k]for q in rows])
            if not i:ref=rows
            if not rows or [x['trial']for x in rows]!=[x['trial']for x in ref]:raise ValueError('unpaired')
            motor=np.array([[q[j]for j in b.NAMES]for q in rows])
            pooled=np.sqrt((motor**2).mean(0))
            if not i:base=pooled;common=motor
            for j,name in enumerate(b.NAMES):
                joints.append(dict(command=key,tag=tag,joint=name,pooled=pooled[j],official=base[j],
                    delta=pooled[j]-base[j],largest_single_delta=(motor-common)[:,j].max()))
            summary.append(dict(command=key,tag=tag,n=len(rows),direction=v('direction').sum(),falls=v('fall').sum(),
                warnings=v('warning').sum(),positive1=(v('min1')>0).sum(),positive200=(v('min200')>0).sum(),
                min1=v('min1').min(),min200=v('min200').min(),max_retreat=v('retreat').max(),
                max_drift=v('drift').max(),max_yaw=v('yaw').max(),
                **{k:v(k).mean()for k in 'speed mae early net retreat yaw drift sd gyro dv power rms peak tilt first200 late200 n200 max5_fr max5_hr fr2 hr2 fr_after hr_after'.split()},
                worst_aggregate_delta=(pooled-base).max(),joint=b.NAMES[(pooled-base).argmax()]))
    return summary,joints

def main(a):
    if len(set(a.axes))!=len(a.axes) or a.stride!=1:raise ValueError('axes')
    torch.set_num_threads(1)
    paths,jobs,plan=inputs(a)
    root=a.out
    if not a.verify:(root/'traces').mkdir(exist_ok=False,parents=True)
    write(root/'plan.json',document(plan),a.verify)
    if any(i<0 or i>=len(jobs) for i in a.replay):raise ValueError('replay index')
    begin=time.monotonic()
    results={};digests={}
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(paths,a))as pool:
        for j,(idx,(record,name,digest))in enumerate(pool.imap_unordered(process,enumerate(jobs))):
            if idx in results or name in digests:raise ValueError('duplicate')
            results[idx]=record;digests[name]=digest
            if j%8==0 or j+1==len(jobs):print(j+1,len(jobs),round(time.monotonic()-begin,1),flush=True)
    if set(digests)!={f.name for f in (root/'traces').glob('*.npz')}:raise ValueError('trace set')
    results=[r for i in range(len(jobs))for r in results[i]]
    summary,joints=report(results,paths,a.axes)
    write(root/'hashes.json',document(digests),a.verify)
    for name,rows in [('trials',results),('summary',summary),('motors',joints)]:
        write(root/(name+'.csv'),csvdata(rows),a.verify)
    for r in summary:print(*(r[k]for k in ('command','tag','n','direction','falls','positive1','positive200')),
          *(round(r[k],6)for k in ('speed','min1','yaw','drift','worst_aggregate_delta')),flush=True)
    print('Verified'if a.verify else 'Recorded',len(jobs),len(results),sha(root/'summary.csv'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    p.add_argument('--axes',nargs='+',choices=list(COMMANDS),default=['yaw'])
    p.add_argument('--tags',nargs='+',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--blocks',type=int,default=24);p.add_argument('--seconds',type=int,default=20)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--stride',type=int,default=1)
    p.add_argument('--verify',action='store_true');p.add_argument('--replay',nargs='*',type=int,default=[])
    p.add_argument('--anchors',type=Path)
    p.add_argument('--engine',choices=['c69'],default='c69')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--repeat',type=int,default=4)
    main(p.parse_args())
