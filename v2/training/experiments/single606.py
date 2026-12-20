"""Cross-check development candidates at the deployment batch size of one.

Each process uses its own ORT instance. The ONNX graph has an extra input
for the development parameters, which permits an accurate single-row check
before a complete compilation. The actual export remains the release test.
"""
import argparse,io,time,multiprocessing as mp
from pathlib import Path
import torch,numpy as np,onnxruntime as ort
from . import lateral411 as lat,sway451,reshape463 as scenarios
from .joint415 import Pool
from .eval414 import OUT,matrix
from .lateral411 import sha,read,save,csvwrite,Driver,START,P,KEYS

@torch.no_grad()
def graph():
    d=Driver(1,'models/prior/inverse7.pt','cpu',True)
    obs=torch.zeros(1,57);obs[:,5]=-1.;obs[:,7]=.05
    row=lat.load_params(START)[1:2]
    buf=io.BytesIO()
    torch.onnx.export(d.actor,(obs,row),buf,input_names=['obs','par'],output_names=['actions'],
            opset_version=18,dynamo=False,do_constant_folding=True)
    return buf.getvalue()

def session(net):
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(net,cfg,providers=['CPUExecutionProvider'])

def compile_in_worker(net,ticks,checks):
    global engine,worlds,recorded,steps,driver
    torch.set_num_threads(1);lat.context=scenarios.world
    steps=ticks;engine=session(net)
    worlds={};recorded=checks
    # Driver only needs its buffer shapes and the ORT actor below.
    driver=Driver(1,'models/prior/inverse7.pt','cpu',True)

@torch.no_grad()
def replay(payload):
    label,idx,values=payload
    if label not in worlds:worlds[label]=lat.load_world(label,steps)
    world=worlds[label]
    original=recorded.get(idx) if label=='flat' else None
    calls=[]
    def actor(obs,q):
        y=engine.run(None,{'obs':obs.numpy(),'par':q.numpy()})[0]
        if original:calls.append(y[0].copy())
        return torch.from_numpy(y)
    driver.actor=actor
    d,h=sway451.run(driver,world,values[None],1,.05,True)
    if original:
        f=Path(original)
        with np.load(f)as data:expected=data['actions'].astype('f')
        count=min(len(expected),steps)
        np.testing.assert_array_equal(np.array(calls)[:count],expected[:count],err_msg=str(f))
    return idx,d,h,world[2]if idx==0 else None

def gather(a):
    pool=Pool(a.source);checks={};known={};inputs={};mapping={}
    for spec in a.select:
        name,slots=spec.split(':')
        path=P/('stage'+name[:3])/(name+'.json')
        values=matrix(read(path));inputs[str(path)]=sha(path)
        for idx in map(int,slots.split(',')):
            if idx<0 or idx>=len(values):raise ValueError((name,idx))
            m=len(pool.rows)
            pool.add(values[idx],bank=name,index=idx)
            key=name+':'+str(idx)
            if len(pool.rows)>m:mapping[key]=m
            else:
                pos=next(r['slot']for r in pool.rows if np.array_equal(np.array(r['values'],dtype='f'),values[idx]))
                mapping[key]=pos
    for spec in a.check:
        name,idx,tag,folder=spec.split(':')
        p=mapping[name+':'+idx]
        artifact=P/'stage418'/folder/(tag+'.npz');desc=read(artifact.with_suffix('.json'))
        assert sha(artifact)==desc['trace']and sha(Path('models',tag+'.onnx'))==desc['sha256']
        checks[p]=str(artifact);known[str(p)]=dict(tag=tag,trace=desc['trace'],policy=desc['sha256'])
    target=P/('stage'+a.name[:3])/(a.name+'.json')
    if target.exists():raise ValueError('used name')
    pool.store(target,sources=inputs,parent=sha(a.source),mapping=mapping,known=known,
                  script=sha(Path(__file__)),controller=sha(Path('s10/control.py')))
    return target,checks

def main(a):
    if a.steps<350:raise ValueError('use at least seven seconds')
    torch.set_num_threads(1)
    folder=OUT/a.name;folder.mkdir(exist_ok=False,parents=True)
    tic=time.monotonic()
    bank,checks=gather(a);params=matrix(read(bank))
    if not np.array_equal(params[0],lat.load_params(START)[1].numpy()):raise ValueError('reference mismatch')
    cfg=dict(bank=str(bank),source=sha(bank),indices=list(range(len(params))),scenes=a.scenes,cmd=.05,
             steps=a.steps,code=sha(Path(__file__)),control=sha(Path('s10/control.py')),
             metrics=sha(Path(sway451.__file__)),batch_size=1)
    save(folder/'plan.json',cfg)
    net=graph()
    with mp.get_context('fork').Pool(a.workers,initializer=compile_in_worker,
                                    initargs=(net,a.steps,checks))as pool:
        for scene in a.scenes:
            jobs=[(scene,i,v) for i,v in enumerate(params)]
            rec=pool.map(replay,jobs,chunksize=1)
            assert [item[0]for item in rec]==cfg['indices']
            stats={k:np.concatenate([r[1][k]for r in rec])for k in rec[0][1]}
            for key in ['full','heading','soft','walk']:stats[key]=lat.cost(stats,key)
            h=np.concatenate([r[2]for r in rec],1)
            np.savez_compressed(folder/(scene+'.npz'),logs=h,reference=rec[0][3])
            csvwrite(folder/(scene+'.csv'),lat.rows(stats,0,scene))
            print(scene,'rows',len(rec),'time',round(time.monotonic()-tic,1),
                  'verified',sorted(checks)if scene=='flat'else [],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--source',type=Path,default=P/'s554b.json')
    p.add_argument('--steps',type=int,default=500);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--scenes',nargs='+',default=['flat','seat0','seat4','seat8'])
    p.add_argument('--select',nargs='+',required=True);p.add_argument('--check',nargs='*',default=[])
    main(p.parse_args())
