"""Train against the actual simulated SDK command and observation packets.

The in-memory training callback is restricted to pure forward rollouts.
It is never used for the independent ONNX and SDK checks.
"""
from pathlib import Path
import argparse,ctypes as ct,multiprocessing as mp,time,os,json
import numpy as np,torch
import baseline as b
from s10 import sdk_replay as sdk
C=Path('experiments/stageb43')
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

def simulate(par,delay,seconds,idle=.5,hold=5,target=.05):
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
            if x[7]!=0. or x[8]!=0. or abs(x[6]-target)>1.e-7:raise ValueError(x[6:9])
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
        _,v=sdk.simulate(m,handle,np.array([target/1.5,0.,0.],'f'),seconds,hold,'seated',idle,delay)
    except Exception:
        if seen:raise seen[0]
        raise
    finally:
        lib.offline_actor630(None)
        lib.replay_close(handle)
        sdk.warmup=WARM
    if len(trajectory)!=seconds*50:raise ValueError('missing tick')
    return v,np.asarray(trajectory)

from s10.control import CONFIG,KEYS
from .boundC66 import path,sha
MODEL=Path('models/sc86c.json')
ENG=P/'stagec69/c69a'
def measure(task):
    i,d,n,tag,archive=task
    v,obs=simulate(rows[i],d,n)
    if i==0:
        src=(P/'staged04'/('sb75af-'+str(d))/'physical_x-candidate.npz')
        with np.load(src)as ref:
            for k,x in v.items():
                r=ref[k][:len(x)]
                bad=np.flatnonzero(np.any((x!=r).reshape(len(x),-1),axis=1))
                if len(bad):raise ValueError((d,k,len(bad),int(bad[0]),float(np.max(abs(x-r)))))
    h=v['poses'].astype(float)
    z=(h[:,0]+1j*h[:,1]);z=(z-z[0])*np.exp(-1j*h[0,3])
    yaw=np.unwrap(h[:,3])-h[0,3]
    vel=50.*np.diff(z)*np.exp(-.5j*(yaw[1:]+yaw[:-1]))
    tau=v['torque'].astype(float)
    moments=np.sqrt(np.mean(tau*tau,(0,1)))
    c=np.r_[0.,np.cumsum(vel.real)]
    minimum=lambda k:float(((c[k:]-c[:-k])/k).min())
    r=np.rad2deg(yaw)
    if archive:
        with (P/'staged12'/tag/f'{i}-{d}.npz').open('xb')as f:
            np.savez_compressed(f,obs=obs,h=h,commands=v['commands'],load=np.mean(tau*tau,1))
    return dict(i=i,d=d,speed=float(vel.real.mean()),std=float(vel.real[100:].std()),
        min1=minimum(50),min200=minimum(10),offset=float(z.imag[-1]),drift=float(abs(z.imag).max()),
        angle=float(r[-1]),peak_angle=float(abs(r).max()),dyaw=float((r[-1]-r[-501])*.1),
        rms=float(np.sqrt(np.mean(tau*tau))),gyro=float(np.sqrt(np.mean(np.sum((4*obs[:,0:2])**2,1)))),
        leg=float(20.*np.sqrt(np.mean(np.diff(obs[:,25:37].astype(float),axis=0)**2))),motor=moments.tolist(),
        peaks=float(abs(tau).max()))
def main(a):
    tic=time.monotonic()
    f=P/'staged12'/a.tag
    f.mkdir(parents=True,exist_ok=False)
    src=P/('stage'+a.bank[:3])/(a.bank+'.json')
    doc=read(src)
    assert doc['keys']==list(KEYS)
    opts=doc['options']
    assert all(t['axis']==0 and len(t['values'])==len(KEYS) for t in opts)
    read_forward=read(Path('models/sd00af.json'))['parameters']['forward']
    np.testing.assert_array_equal(opts[0]['values'],[read_forward[k]for k in KEYS])
    if a.ids:ids=a.ids
    else:ids=list(range(len(opts)))
    if ids[0]!=0:raise ValueError('include original')
    arr=np.array([r['values']for r in opts],'f')
    jobs=[(i,d,a.seconds,a.tag,a.trace)for i in ids for d in a.delays]
    print('trials',len(opts),len(jobs),flush=True)
    with mp.get_context('fork').Pool(a.workers,initializer=initialize,initargs=(ENG,arr)) as pool:
        results=[]
        for j,x in enumerate(pool.imap_unordered(measure,jobs)):
            results.append(x)
            print(j,x['i'],x['d'],*[round(x[k],6)for k in ('speed','offset','angle','dyaw','rms')],round(time.monotonic()-tic,1),flush=True)
    doc=dict(keys=list(KEYS),options=opts,args=vars(a),sources={str(p):sha(p)for p in (
        Path(__file__),ENG/'model.so',Path('s10/control.py'),RUNNER,MODEL,src)},
        results=sorted(results,key=lambda v:(v['i'],v['d'])))
    with (f/'results.json').open('x')as fp:json.dump(doc,fp,allow_nan=False)
    print('done',len(results),sha(f/'results.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',required=True)
    p.add_argument('tag');p.add_argument('--seconds',type=int,default=36)
    p.add_argument('--delays',nargs='+',type=int,default=[4]);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--ids',nargs='+',type=int);p.add_argument('--trace',action='store_true')
    main(p.parse_args())
