"""Verify ordinary command parity and all three complete active-axis exports."""
import argparse
import hashlib
import multiprocessing as mp,time
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def session(p):
    a=ort.SessionOptions()
    a.log_severity_level=3
    a.intra_op_num_threads=1
    a.inter_op_num_threads=1
    s=ort.InferenceSession(str(p),sess_options=a,providers=['CPUExecutionProvider'])
    assert s.get_inputs()[0].name=='obs' and s.get_inputs()[0].shape==[1,57]
    assert s.get_outputs()[0].shape==[1,16]
    return s
def predict(s,data):
    out=np.concatenate([s.run(None,{'obs':x[None]})[0] for x in data])
    if out.shape!=(len(data),16) or not np.isfinite(out).all():raise ValueError('bad policy output')
    return out
def setup(old,new,compare,x):
    global a,b,c,states
    a=session(old);b=session(new);c=session(compare) if compare else None
    states=x

def row(task):
    name,v,fixed=task
    obs=states.copy()
    obs[:,6:9]=v
    baseline=predict(a,obs)
    candidate=predict(b,obs)
    different=np.any(candidate!=baseline,axis=1)
    out=dict(commands=v,n=len(obs),max_abs=float(abs(candidate-baseline).max()),
             changed=int(different.sum()))
    if fixed and out['changed']:raise AssertionError((name,out))
    if c is not None:
        target=predict(c,obs)
        if not np.array_equal(candidate,target):raise AssertionError((name,float(abs(candidate-target).max())))
        out['matched_full']=len(states)
    return name,out

def check(args):
    tag=args.tag
    ref=args.base
    new=Path('models')/(tag+'.onnx')
    old=Path('models')/(ref+'.onnx')
    compare=Path('models')/(args.match+'.onnx') if args.match else None
    src=args.observations
    x=np.load(src,allow_pickle=False)['obs'].astype('f')
    rng=np.random.default_rng(904237)
    # Include factory action histories, step/stop histories and imperfect sensors.
    states=np.concatenate([x[:80],x[80::4],x[5::5]],axis=0)
    states[-100:,:6]+=rng.normal(size=(100,6))*.004
    states[-55:,41:]=0.
    states[-10:,41:]=rng.normal(size=(10,16))*.4
    if args.small:states=states[::4]
    fixed={'idle':[0,0,0],'forward':[.05,0,0],'turn':[0,0,.05],
           'raw_x':[.075,0,0],'raw_turn':[0,0,.03],
           'reverse':[0,-.05,0],'approach':[.8,0,0],
           'near_lower':[0,0.01499,0],'near_upper':[0,.08605,0],
           'small':[0,.014,0],'ordinary':[0,.1,0],
           'angled':[.015,.05,.015],'rolling':[.05,.05,0],
           'with_turn':[0,.05,.005],'with_x':[.005,.05,0],
           'bias':[-.003,.05,-.002],'medium':[.002,.13,0],
           'bias_25':[0,.025,.0041],'rolling_25':[.004,.025,0],
           'limit_low':[0,0.014999,0],'limit_high':[0,.086,0],'negative':[0,-.025,0]}
    fixed.update(reverse_yaw=[0,0,-.05],cross_yaw=[.002,-.0011,.05],
           cross_near=[.003,0,.05],high_yaw=[0,0,.08],low_yaw=[0,0,.031],
           slow_left=[0,.05,0],slow_extra=[0,.025,0],near_yaw_low=[0,0,.03099],
           near_yaw_high=[0,0,.06901],yaw_normal=[0,0,.29])
    anchors={'y':[0,.05,0],'below':[0,.044,0],'above':[0,.061,0],
             'raw_y':[0,.025,0],'start':[0,.023,0],'step_on':[0,.01500,0],'threshold':[0,0.015001,0],'blend':[0,.035,0],
             'lower':[0,.02695,0],'stop':[0,.08,0],'mixed':[.00175,.025,.0013]}
    # Test all three single-axis increments and their blend boundaries.
    fixed.update(forward_low=[.03099,0,0],forward_high=[.06901,0,0],
        bias_forward=[.05,0,.00151],bias_front=[.05,.0006,.00091],
        reverse_forward=[-.05,0,0],rolling_start=[.028,0,0],rolling_end=[.072,0,0],
        ordinary_turn=[.4,0,.2],transition=[.18,0,0])
    anchors.update(forward=fixed.pop('forward'),blend_x_lo=[.036,0,0],
        blend_x_hi=[.062,0,0],near_x_y=[.05,.0009,0],near_x_turn=[.05,0,.001])
    fixed.pop('slow_left')
    fixed.pop('slow_extra')
    anchors.update(turn=fixed.pop('turn'),turn_low=[0,0,.037],
             turn_high=[0,0,.062],turn_vx=[.0017,0,.05],turn_vy=[0,-.0005,.05])
    table={}
    tic=time.monotonic()
    tasks=[(name,v,name in fixed)for name,v in {**fixed,**anchors}.items()]
    with mp.get_context('fork').Pool(args.workers,initializer=setup,initargs=(old,new,compare,states))as pool:
        for key,out in pool.imap_unordered(row,tasks):
            table[key]=out
            print(key,len(states),'changed',out['changed'],round(time.monotonic()-tic,1),flush=True)
    table={k:table[k]for k in [*fixed,*anchors]}
    if table['forward']['changed']==0:raise AssertionError('missing positive forward modification')
    if table['turn']['changed']==0:raise AssertionError('missing positive angular modification')
    if table['y']['changed']==0:raise AssertionError('missing lateral modification')
    result=dict(forward=table['forward']['changed'],lateral=table['y']['changed'],slow=table['raw_y']['changed'],reference=digest(old),policy=digest(new),obs=digest(src),code=digest(Path(__file__)),
                runtime=ort.__version__,comparison=digest(compare)if compare else None,
                tested=len(fixed)*len(states),matched=sum(len(states)-table[k]['changed']for k in fixed),changed=table['turn']['changed'],cases=table)
    print(tag,'matched',result['matched'],'positive yaw changed',result['changed'],'/',len(states))
    if args.out:
        if args.verify:
            if result!=json.loads(args.out.read_bytes()):raise ValueError('audit changed')
        else:
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open('x')as stream:json.dump(result,stream,indent=2,allow_nan=False)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('tag')
    a.add_argument('--workers',type=int,default=4)
    a.add_argument('--base',default='sa69af')
    a.add_argument('--match')
    a.add_argument('--out',type=Path)
    a.add_argument('--small',action='store_true')
    a.add_argument('--verify',action='store_true')
    a.add_argument('--observations',type=Path,default=Path('experiments/stage418/candidates422/s392a.npz'))
    check(a.parse_args())
