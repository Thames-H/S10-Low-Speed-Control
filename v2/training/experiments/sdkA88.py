"""Build and test an offline S10 SDK fixture accepting an actual ONNX path.

Run from a clean trusted project root, after build_runner.sh and build935.
All transport is in-memory. Does not write to the upstream SDK checkout.
"""
import argparse, ctypes as ct, json, os, tempfile, time
from pathlib import Path
import numpy as np
from .replay938 import run, Engine, INFER, sha, sdk, simulate, b

HEADER=Path('sources/s10_policy_runner.hpp')
UPSTREAM='ccf4436a2dc8a6d70a1ad54fc083fc735976addd0088c11d24a034cf253d37e1'
EXTRA=Path('experiments/fileA88.hpp')
FILES=[HEADER,EXTRA,Path('experiments/fast935.h'),Path('experiments/replay938.py'),
       Path('experiments/sdkA88.py'),Path('tests/sdk_runner.cc'),
       Path('sources/sdk-runner/s10_control_parameters.cpp'),Path('s10/sdk_replay.py')]

def guard(ok,message):
    if not ok:raise ValueError(message)

def generate(n):
    guard(sha(HEADER)==UPSTREAM,'unexpected S10 SDK version')
    data=HEADER.read_text()
    start,end,signature,body=[data.index(z) for z in
        ('        session_options_.SetIntraOpNumThreads','kp_ = Vec4f',
         '    VecXf Onnx_infer(VecXf current_observation)','RobotAction getRobotAction(')]
    guard(start<end<signature<body,'unexpected header layout')
    construct=f'        compiled_.reset(s10_offline::open_file(policy_path_,{n}));\n        '
    # Do not expose the evaluator pointer. Keep the public inference API.
    infer='private:\n'+INFER.replace('    VecXf Onnx_infer','public:\n    VecXf Onnx_infer')
    return ('// Generated offline evaluator for paired in-memory tests.\n'
            '#include "fileA88.hpp"\n'+data[:start]+construct+data[end:signature]+infer+data[body:])

def manifest(path,policy):
    return dict(policy=sha(policy),bytes=policy.stat().st_size,native=sha(path/'s10fast.so'),
        sdk=sha(path/'libonnxruntime.so.1'),header=sha(path/'by-file/s10_policy_runner.hpp'),
        runner=sha(path/'by-file/file.so'),inputs={str(f):sha(f)for f in FILES})

def build(path,policy):
    # Check matching model / ORT / compiled evaluator before using them.
    Engine(path/'s10fast.so',policy).close()
    d=path/'by-file'
    text=generate(policy.stat().st_size)
    d.mkdir()
    (d/'s10_policy_runner.hpp').write_text(text)
    run(['g++','-std=c++17','-O3','-fPIC','-shared','-Wall','-Wextra','-Werror',
        '-isystem',d,'-Iexperiments','-Itests/fixture','-isystem',os.environ.get('EIGEN_INCLUDE_DIR','/usr/include/eigen3'),
        '-isystem','sources/sdk-ort/include','-isystem','sources','-isystem','sources/sdk-runner',
        'tests/sdk_runner.cc','sources/sdk-runner/s10_control_parameters.cpp',
        '-L'+str(path),'-Lsources/sdk-ort/lib','-Wl,-rpath,$ORIGIN/..','-Wl,-Bsymbolic-functions',
        '-l:s10fast.so','-l:libonnxruntime.so.1.22.0','-lcrypto','-o',d/'file.so'])
    (d/'manifest.json').write_text(json.dumps(manifest(path,policy),indent=2)+'\n')

def load(path,policy):
    d=path/'by-file'
    guard(json.loads((d/'manifest.json').read_text())==manifest(path,policy),'fixture changed')
    guard((d/'s10_policy_runner.hpp').read_text()==generate(policy.stat().st_size),'wrong constructor')
    Engine(path/'s10fast.so',policy).close()
    lib=ct.CDLL(str((d/'file.so').resolve()))
    for name in ('replay_start','replay_error','replay_tick','replay_close'):
        upstream=getattr(sdk.lib,name);method=getattr(lib,name)
        method.restype=upstream.restype;method.argtypes=upstream.argtypes
    return lib

def checks(lib,policy):
    rejected={}
    def attempt(name,fn,expected):
        h=lib.replay_start(os.fsencode(fn))
        if h:
            lib.replay_close(h)
            raise AssertionError(name+' unexpectedly accepted')
        msg=lib.replay_error().decode()
        guard(expected in msg,name+' wrong error '+msg)
        rejected[name]=msg
    with tempfile.TemporaryDirectory()as folder:
        test=Path(folder)/'alternate name.onnx'
        data=bytearray(policy.read_bytes())
        attempt('missing',test,'Cannot read')
        attempt('digest_instead_of_filename',Path(folder)/sha(policy),'Cannot read')
        test.write_bytes(data[:-1])
        attempt('short',test,'length mismatch')
        test.write_bytes(data+b'X')
        attempt('long',test,'length mismatch')
        for i,j in enumerate([0,len(data)//2,len(data)-1]):
            data[j]^=1;test.write_bytes(data)
            attempt('changed_'+str(i),test,'SHA-256 mismatch')
            data[j]^=1
        test.write_bytes(data)
        h=lib.replay_start(os.fsencode(test))
        if not h:raise RuntimeError(lib.replay_error().decode())
        lib.replay_close(h)
    return rejected

def identical(x,y,label):
    guard(set(x)==set(y),'fields '+label)
    for k,u in x.items():
        v=y[k]
        if (not np.isfinite(u).all()or u.shape!=v.shape or u.dtype!=v.dtype or
                u.tobytes()!=v.tobytes()):raise AssertionError((label,k,u.shape,v.shape))

def replay(a):
    if a.build:build(a.folder,a.policy)
    lib=load(a.folder,a.policy)
    if a.build_only:return
    guard(a.output and not a.output.exists(),'supply a new output file')
    guard(a.seconds>2 and len(set(a.delays))==len(a.delays)and all(0<=v<20 for v in a.delays),'settings')
    cases=[(k,c/b.DDS_GAIN)for k,c in b.cases(False)if k in ('physical_x','physical_y','physical_yaw')]
    cases.extend(('dds_'+k,s)for k,s in zip(('x','y','yaw'),np.eye(3,dtype='f')*.05))
    cases.append(('idle',np.zeros(3,'f')))
    if a.select:
        cases=[row for row in cases if row[0] in a.select]
        guard(len(cases)==len(a.select),'invalid selection')
    model=b.load_model('flat')
    rec=dict(files=manifest(a.folder,a.policy),rejections=checks(lib,a.policy),
             baseline=sha(Path('build/replay.so')),tests=[])
    print('rejected',list(rec['rejections']),flush=True)
    key=os.fsencode(a.policy)
    for delay in a.delays:
        for axis,scale in cases:
            tic=time.monotonic()
            pred=simulate(lib,key,model,scale,a.seconds,delay)
            if a.reference:
                refdir=a.reference/(a.policy.stem+f'-{a.seconds}-{delay}')
                m=json.loads((refdir/'summary.json').read_bytes())['meta']
                guard(m['policy_sha256']==sha(a.policy) and m['delay_ms']==delay and
                      m['seconds']==a.seconds,'reference mismatch')
                file=refdir/(axis+'-candidate.npz')
                with np.load(file,allow_pickle=False)as z:ref={k:z[k]for k in z.files}
                digest=sha(file)
            else:
                ref=simulate(sdk.lib,key,model,scale,a.seconds,delay)
                digest=None
            guard(len(pred['poses'])==a.seconds*50+1,'horizon')
            identical(pred,ref,axis)
            rec['tests'].append(dict(axis=axis,seconds=a.seconds,delay=delay,source=digest,
                values={k:v.size for k,v in pred.items()}))
            print('exact',axis,a.seconds,delay,round(time.monotonic()-tic,2),flush=True)
    with a.output.open('x')as f:json.dump(rec,f,indent=2,allow_nan=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--build',action='store_true');p.add_argument('--build-only',action='store_true')
    p.add_argument('--seconds',type=int,default=10);p.add_argument('--delays',type=int,nargs='+',default=[4])
    p.add_argument('--reference',type=Path);p.add_argument('--select',nargs='+')
    p.add_argument('--output',type=Path)
    replay(p.parse_args())
