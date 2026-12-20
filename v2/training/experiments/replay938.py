"""Rebuild a separate copy of the offline replay fixture around fast935.

Only change construction and inference in a temporary copy of the SDK
policy class. Both warmup and commands come from s10.sdk_replay. Require
bitwise equality of the resulting trajectory, all 80 commands and torques
at every 1 ms substep. The original SDK headers remain untouched.
"""
from pathlib import Path
import argparse,json,ctypes as ct,time,os
import numpy as np
from .fast935 import sha,Engine
from .build935 import run
from s10 import sdk_replay as sdk
import baseline as b

CONSTRUCT="""        compiled_.reset(s10fast_open(policy_path_.c_str()));
        if(!compiled_)throw std::runtime_error(s10fast_error());
        """
INFER="""    std::unique_ptr<S10Fast,decltype(&s10fast_close)> compiled_{nullptr,&s10fast_close};
    VecXf Onnx_infer(VecXf current_observation){
        if(current_observation.size()!=57 || action_dim!=16)
            throw std::runtime_error("Invalid dimensions");
        VecXf y(action_dim);
        if(s10fast_run(compiled_.get(),current_observation.data(),y.data()))
            throw std::runtime_error(s10fast_error());
        return y;
    }

    """

def build(path):
    original=Path('sources/s10_policy_runner.hpp')
    if sha(original)!='ccf4436a2dc8a6d70a1ad54fc083fc735976addd0088c11d24a034cf253d37e1':
        raise ValueError('SDK class changed')
    target=path/'s10_policy_runner.hpp'
    data=original.read_text()
    r,s,t,u=[data.index(z)for z in ('        session_options_.SetIntraOpNumThreads','kp_ = Vec4f',
                                  '    VecXf Onnx_infer(VecXf current_observation)','RobotAction getRobotAction(')]
    target.write_text('#include "fast935.h"\n'+data[:r]+CONSTRUCT+data[s:t]+INFER+data[u:])
    run(['g++','-std=c++17','-O3','-fPIC','-shared','-Wall','-Wextra','-Werror',
        '-isystem',path,'-Iexperiments','-Itests/fixture','-isystem',os.environ.get('EIGEN_INCLUDE_DIR','/usr/include/eigen3'),
        '-isystem','sources/sdk-ort/include','-isystem','sources','-isystem','sources/sdk-runner',
        'tests/sdk_runner.cc','sources/sdk-runner/s10_control_parameters.cpp',
        '-L'+str(path),'-Lsources/sdk-ort/lib','-Wl,-rpath,$ORIGIN','-Wl,-Bsymbolic-functions',
        '-l:s10fast.so','-l:libonnxruntime.so.1.22.0','-o',path/'play.so'])

def load_module(folder,policy):
    lib=ct.CDLL(str((folder/'play.so').absolute()))
    for field in ['replay_start','replay_error','replay_tick','replay_close']:
        src=getattr(sdk.lib,field);func=getattr(lib,field)
        func.restype=src.restype;func.argtypes=src.argtypes
    engine=Engine(folder/'s10fast.so',policy)
    try:
        if engine.lib.s10fast_open(b'0'*64):raise AssertionError('mismatched policy accepted')
        for v in (np.nan,np.inf,-np.inf):
            x=np.zeros((1,57),'f');x[:,7]=v
            try:engine.run(None,dict(obs=x))
            except RuntimeError:pass
            else:raise AssertionError('invalid input accepted')
    finally:engine.close()
    return lib

def simulate(lib,key,m,scale,seconds,delay):
    old=sdk.lib
    ptr=lib.replay_start(key)
    if not ptr:raise RuntimeError(lib.replay_error().decode())
    try:
        sdk.lib=lib
        return sdk.simulate(m,ptr,scale,seconds,5,'seated',.5,delay)[1]
    finally:
        lib.replay_close(ptr)
        sdk.lib=old

def test(a):
    if a.build:build(a.folder)
    if a.only_build:return
    if not a.output or a.output.exists():raise ValueError('pass a new result file')
    if not a.policy or a.seconds<=2 or not all(0<=d<20 for d in a.delays):raise ValueError('settings')
    lib=load_module(a.folder,a.policy)
    probes=[(k,c/b.DDS_GAIN)for k,c in b.cases(False)if k in ('physical_x','physical_y','physical_yaw')]
    probes.extend(('dds_'+k,s)for k,s in zip(('x','y','yaw'),np.eye(3,dtype='f')*.05))
    probes.append(('idle',np.zeros(3,'f')))
    if a.select:
        probes=[row for row in probes if row[0] in a.select]
        if len(probes)!=len(a.select):raise ValueError('unknown case')
    policy=sha(a.policy)
    m=b.load_model('flat')
    report=dict(model=policy,native=sha(a.folder/'s10fast.so'),runner=sha(a.folder/'play.so'),
                upstream=sha(Path('build/replay.so')),code=sha(Path(__file__)),checks=[])
    for delay in a.delays:
        for label,scale in probes:
            start=time.monotonic()
            pred=simulate(lib,policy.encode(),m,scale,a.seconds,delay)
            if a.reference:
                witness=a.reference/(a.policy.stem+f'-{a.seconds}-{delay}')
                info=json.loads((witness/'summary.json').read_bytes())['meta']
                if info['policy_sha256']!=policy or info['delay_ms']!=delay or info['seconds']!=a.seconds:
                    raise ValueError('wrong reference conditions')
                file=witness/(label+'-candidate.npz')
                with np.load(file,allow_pickle=False)as z:ref={k:z[k]for k in z.files}
                refhash=sha(file)
            else:
                ref=simulate(sdk.lib,os.fsencode(a.policy),m,scale,a.seconds,delay)
                refhash=None
            if set(pred)!=set(ref)or len(pred['poses'])!=a.seconds*50+1:raise AssertionError(label)
            for k,x in pred.items():
                y=ref[k]
                if (not np.isfinite(x).all() or x.shape!=y.shape or x.dtype!=y.dtype
                        or x.tobytes()!=y.tobytes()):
                    raise AssertionError((delay,label,k,x.shape,y.shape,float(abs(x-y).max())))
            report['checks'].append(dict(case=label,seconds=a.seconds,delay=delay,
                     reference=refhash,values={k:z.size for k,z in pred.items()}))
            print('exact',label,a.seconds,delay,round(time.monotonic()-start,2),flush=True)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('x')as f:json.dump(report,f,indent=2,allow_nan=False)
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('folder',type=Path)
    q.add_argument('--policy',type=Path)
    q.add_argument('--output',type=Path)
    q.add_argument('--reference',type=Path)
    q.add_argument('--select',nargs='+')
    q.add_argument('--seconds',type=int,default=10)
    q.add_argument('--delays',nargs='+',type=int,default=[4])
    q.add_argument('--build',action='store_true')
    q.add_argument('--only-build',action='store_true')
    test(q.parse_args())
