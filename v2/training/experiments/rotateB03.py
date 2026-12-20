"""Pure positive-yaw development trajectories, separate from held-out tests.

The small-batch development engine must agree with the fixed ONNX and
uncompiled ONNX on all calibration episodes. Check every single action.
"""
import argparse,multiprocessing as mp,time
from pathlib import Path
import numpy as np,torch
from .hillsA44 import draw,scenario,read,save,sha,P
from .native613 import Engine
from .single606 import session
from s10.search import load_params
from s10.validate import summarize,Starts,Domain
import baseline as b

ROOT=P/'stageb03'
ENG=P/'stageb03'
REF=Path('models/sa19af.onnx')
CFG=P/'sa19a.json'
def facts():
    files={'reference':REF,'params':CFG,'compiled':ENG/'b03a/model.so','source':ENG/'dev.onnx',
           'inputs':ENG/'b03a/spec.json','runner':Path('build/native613.so')}
    obj={k:sha(p)for k,p in files.items()}
    obj['controller']=sha(Path('s10/control.py'))
    assert obj['reference']==read(REF.with_suffix('.json'))['policy_sha256']
    return obj

def world(c,n):
    if c:
        sim,normal,noise=scenario(c,n)
    else:
        sim=Starts([Domain()]).batch([0],1)
        normal=None;noise=np.zeros((n,1,57),'f')
    sim.reset();sim.obs[0,8]=.05
    return sim,normal,noise

def init(a):
    global net,orig,actual,base,opt
    torch.set_num_threads(1)
    opt=a;net=Engine(ENG/'b03a')
    orig=session((ENG/'dev.onnx').read_bytes())
    actual=b.policy_session(REF)
    base=load_params(CFG)[2:3].numpy()

def check(job):
    i,c=job
    label=c['label']if c else 'default'
    sim,normal,noise=world(c,opt.ticks)
    h=np.empty((opt.ticks,48),'f')
    packet=np.empty((opt.ticks,57),'f')
    y=np.empty((opt.ticks,16),'f')
    for t,delta in enumerate(noise):
        obs=sim.obs+delta;packet[t]=obs[0]
        args={'obs':obs,'par':base}
        act=net.run(None,args)[0].copy()
        for value,k in [(orig.run(None,args)[0],'parameterized'),(actual.run(None,{'obs':obs})[0],'published')]:
            if not np.array_equal(act,value):
                raise ValueError((label,t,k,act,value))
        h[t]=sim.step(act)[0];y[t]=act[0]
        if normal is not None:h[t,3]=normal@sim.ds[0].qpos[:3]
    if not np.isfinite(h).all():raise ValueError(label)
    out=summarize(h,(0.,0.,.05))
    path=ROOT/opt.name/(label+'.npz')
    with path.open('xb')as f:np.savez_compressed(f,h=h,obs=packet,act=y)
    return i,dict(label=label,rows=len(h),digest=sha(path),results=out)

def main(a):
    start=time.monotonic()
    meta=facts()
    dest=ROOT/a.name
    dest.mkdir(parents=True,exist_ok=False)
    cases=[None]+draw(a.seed,a.blocks,20)
    if a.limit:cases=cases[:a.limit]
    rows=[]
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(a,))as pool:
        for i,r in pool.imap_unordered(check,enumerate(cases)):
            u=r['results'];rows.append((i,r))
            print(i,r['label'],u['axis_response'],u['max_deviation_m'],round(time.monotonic()-start,2),flush=True)
    save(dest/'audit.json',dict(args=vars(a),engines=meta,script=sha(Path(__file__)),
                    results=[r for i,r in sorted(rows)],cases=cases))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name');cli.add_argument('--seed',type=int,default=1863119)
    cli.add_argument('--blocks',type=int,default=2);cli.add_argument('--ticks',type=int,default=625)
    cli.add_argument('--limit',type=int,default=0);cli.add_argument('--workers',type=int,default=5)
    main(cli.parse_args())
