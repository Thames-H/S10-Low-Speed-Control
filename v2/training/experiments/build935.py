"""Build an optional S10 CPU evaluator from an in-tree compact model.

Use from an unpacked project root. The input ONNX is never modified.
Verify with experiments.cycle934 and closed-loop SDK replays.
"""
from pathlib import Path
import argparse,os,subprocess,platform,json,time,math
from .inline935 import build,require,digest

HERE=Path('experiments')
def sha(p):return digest(p.read_bytes())
def run(cmd):
    print('+',' '.join(map(str,cmd)),flush=True)
    subprocess.run([str(q) for q in cmd],check=True)

def embedded(folder,policy,plan,dest):
    slots=plan['slots']
    require(slots['obs'][1]==[1,57] and slots['actions'][1]==[1,16],'57 to 16 layout')
    tables=[]
    with dest.open('x') as f:
        f.write('static constexpr const char kPolicy[]="'+sha(policy)+'";\n')
        f.write(f"static constexpr size_t kFloats={plan['volume']}, kObs={slots['obs'][0]}, kActions={slots['actions'][0]};\n")
        for j,op in enumerate(plan['modules']):
            data=(folder/op['path']).read_bytes()
            require(op['sha']==digest(data),'subgraph hash')
            f.write(f'alignas(64) static constexpr char graph{j}[]=\n')
            for start in range(0,len(data),64):
                f.write('"'+''.join('\\%03o'%b for b in data[start:start+64])+'"\n')
            f.write(';\n')
            ins,outs=op['ins'],op['outs']
            f.write(f'static constexpr View layout{j}[]={{\n')
            for k in ins+outs:
                offset,shape=slots[k]
                f.write('{%d,%d},\n'%(offset,math.prod(shape)))
            f.write('};\n')
            tables.append('{graph%d,%d,%d,%d,layout%d},\n'%(j,len(data),len(ins),len(outs),j))
        f.write('static constexpr Network networks[]={\n'+''.join(tables)+'};\n')

def compile_actor(policy,root,level='1',cc='g++'):
    tic=time.monotonic()
    if not __debug__:raise RuntimeError('Python assertions required')
    if not policy.is_file()or policy.suffix!='.onnx':raise ValueError(policy)
    source=sha(policy)
    meta=policy.with_suffix('.json')
    if meta.is_file():
        require(json.loads(meta.read_bytes())['policy_sha256']==source,'source SHA-256')
    root.mkdir(parents=True,exist_ok=False)
    sdk=Path('sources/sdk-ort')
    lib=sdk/'lib/libonnxruntime.so.1.22.0'
    require(lib.is_file(),'SDK library not found')
    hdr=sdk/'include'
    (root/'libonnxruntime.so.1').symlink_to(os.path.relpath(lib.resolve(),root.resolve()))
    shared=[cc,'-std=c++17','-O'+level,'-isystem',hdr,'-Wall','-Wextra','-Werror']
    links=['-L'+str(sdk/'lib'),'-Wl,-rpath,$ORIGIN','-l:libonnxruntime.so.1.22.0']
    run(shared+[HERE/'extract931.cc',*links,'-o',root/'extract'])
    extended=root/'extended.onnx'
    run([root/'extract',policy,extended])
    plan=build(extended,root/'graph')
    embedded(root/'graph',policy,plan,root/'embedded.inc')
    run([cc,'-std=c++17','-O'+level,'-fPIC','-fno-math-errno','-fno-trapping-math',
         '-ffp-contract=off','-fvisibility=hidden','-c',root/'graph/model.cpp','-o',root/'math.o'])
    so=root/'s10fast.so'
    run(shared+['-ffp-contract=off','-fPIC','-shared','-I'+str(root),HERE/'fast935.cc',
                root/'math.o',*links,'-o',so])
    require(sha(policy)==source,'source changed during the build')
    src=['axis759.py','inline935.py','build935.py','extract931.cc','fast935.h','fast935.cc']
    record=dict(policy=source,extended=sha(extended),graph=sha(root/'graph/spec.json'),
        native=sha(so),sdk=sha(lib),architecture=platform.machine(),
        compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0],
        level=level,sources={q:sha(HERE/q)for q in src},network_count=len(plan['modules']))
    (root/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    print('built',so,source,sha(so),'seconds',round(time.monotonic()-tic,2))
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('policy',type=Path);q.add_argument('out',type=Path)
    q.add_argument('--level',choices=['0','1','2'],default='1')
    a=q.parse_args()
    compile_actor(a.policy,a.out,a.level)
