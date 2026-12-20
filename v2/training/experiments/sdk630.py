"""Train against the actual simulated SDK command and observation packets.

The in-memory training callback is restricted to pure sideways rollouts.
It is never used for the independent ONNX and SDK checks.
"""
from pathlib import Path
import argparse,ctypes as ct,multiprocessing as mp,time,os,json
import numpy as np,torch
import baseline as b
from s10 import sdk_replay as sdk
from .scalar610 import C
from .native613 import Engine
from .single606 import graph,session
from .lateral411 import P,save,sha,read
from .eval414 import matrix
from .sdkdiag426 import report

RUNNER=Path('build/learn630.so')
ROOT=P/'stage302'/'extended'
WARM=sdk.warmup
def initialize(net,values):
    global engine,rows,bridge
    torch.set_num_threads(1)
    rows=values
    lib=ct.CDLL(str(RUNNER.absolute()))
    for name in ('replay_tick','replay_start','replay_close','replay_error'):
        src=getattr(sdk.lib,name)
        dest=getattr(lib,name);dest.restype=src.restype
        if src.argtypes is not None:dest.argtypes=src.argtypes
    bridge=ct.CFUNCTYPE(ct.c_int,ct.POINTER(ct.c_float),ct.POINTER(ct.c_float))
    lib.offline_actor630.argtypes=[ct.c_void_p]
    lib.offline_actor630.restype=None
    sdk.lib=lib
    engine=Engine(net)if isinstance(net,Path)else session(net)

def simulate(par,delay,seconds,idle=.5,hold=5):
    m=b.load_model()
    lib=sdk.lib
    lib.offline_actor630(None)
    handle=lib.replay_start(os.fsencode(b.POLICY))
    if not handle:raise RuntimeError(lib.replay_error().decode())
    seen=[];trajectory=[]
    p=par[None]
    @bridge
    def compute(sensor,action):
        try:
            x=np.ctypeslib.as_array(sensor,shape=(57,))
            y=np.ctypeslib.as_array(action,shape=(16,))
            if x[6]!=0. or x[8]!=0. or abs(x[7]-.05)>1.e-7:raise ValueError(x[6:9])
            if x[3]**2+x[4]**2>.025 or x[5]>=-.85:raise ValueError('outside full engagement')
            y[:]=engine.run(None,{'obs':x[None],'par':p})[0][0]
            trajectory.append(x.copy())
            return 0
        except Exception as error:
            seen.append(error);return 1
    def prepare(*args):
        value=WARM(*args)
        lib.offline_actor630(compute)
        return value
    try:
        sdk.warmup=prepare
        _,v=sdk.simulate(m,handle,np.array([0.,.1,0.],'f'),seconds,hold,'seated',idle,delay)
    except Exception:
        if seen:raise seen[0]
        raise
    finally:
        lib.offline_actor630(None)
        lib.replay_close(handle)
        sdk.warmup=WARM
    if len(trajectory)!=seconds*50:raise ValueError('missing tick')
    return v,np.asarray(trajectory)

def task(item):
    tag,i,delay,n,check,savepath=item
    raw,obs=simulate(rows[i],delay,n)
    verified={}
    if check:
        src=ROOT/(tag+'-60-'+str(delay))/'physical_y-candidate.npz'
        with np.load(src)as ref:
            for k,v in raw.items():
                base=ref[k][:len(v)]
                different=np.flatnonzero(np.any((v!=base).reshape(len(v),-1),axis=1))
                verified[k]=[len(different),int(different[0])if len(different)else -1,float(np.max(abs(v-base)))]
    pose=raw['poses']
    r=np.unwrap(pose[:,3]);world=pose[:,0]+1j*pose[:,1]
    y=(np.diff(world)*50*np.exp(-.5j*(r[1:]+r[:-1]))).imag
    axis=(world-world[0])*np.exp(-1j*r[0])
    yaw=np.rad2deg(abs(r-r[0])).max()
    rms=np.sqrt((raw['torque']**2).mean((0,1)))
    c=np.r_[0.,y.cumsum()]
    output=dict(tag=tag,row=i,delay=delay,seconds=n,compared=verified,drift=float(abs(axis.real).max()),
        avg=float(y.mean()),yaw=float(yaw),min200=float((c[10:]-c[:-10]).min()*.1),back=int((y<0.).sum()),
        peak=float(y.max()),min1=float((c[50:]-c[:-50]).min()*.02),steady_sd=float(y[150:].std()),
        motor=rms.tolist())
    if savepath:
        np.savez_compressed(savepath/(tag+'-'+str(delay)+'.npz'),obs=obs,**raw)
    return output

def main(a):
    tic=time.monotonic();torch.set_num_threads(1)
    out=P/'stage630'/a.name
    out.mkdir(exist_ok=False,parents=True)
    data={};sources={};inputs={};jobs=[]
    for token in [*a.check,*a.select]:
        k,i,tag=token.split(':')
        if tag in data:raise ValueError(tag)
        if k not in inputs:
            src=P/('stage'+k[:3])/(k+'.json');inputs[k]=matrix(read(src));sources[k]=sha(src)
        data[tag]=inputs[k][int(i)]
        for t in a.delays:
            jobs.append((tag,tag,t,a.seconds,token in a.check,out if a.trace else None))
    net=graph() if a.native=='ort'else C/a.native
    if a.native!='ort':
        meta=read(net/(a.verified+'.json'))
        assert meta['compiled']==sha(net/'model.so')and meta['inputs']==sha(net/'spec.json')
        assert meta['runner']==sha(Path('build/native613.so'))and sum(r[2]for r in meta['tests'])>=9000
    save(out/'plan.json',dict(opts=vars(a),inputs=sources,code=sha(Path(__file__)),runner=sha(RUNNER)))
    found=[]
    with mp.get_context('fork').Pool(a.workers,initializer=initialize,initargs=(net,data))as pool:
        for k,item in enumerate(pool.imap_unordered(task,jobs)):
            found.append(item)
            print(k+1,item['tag'],item['delay'],round(item['avg'],5),round(item['yaw'],3),item['back'],
                    item['compared'],round(time.monotonic()-tic,1),flush=True)
    save(out/'results.json',found)
    assert all(all(not v[0]for v in r['compared'].values())for r in found),'mismatch in SDK packet replay'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--native',default='ort');p.add_argument('--verified',default='615b')
    p.add_argument('--check',nargs='+',default=['625a:166:s625af','621d:76:s621bf'])
    p.add_argument('--select',nargs='+',default=[]);p.add_argument('--seconds',type=int,default=14)
    p.add_argument('--delays',type=int,nargs='+',default=[0,4,8]);p.add_argument('--trace',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args())
