"""Optional local training accelerator for the development actor.

Use the actual ORT extended graph. Lower small arithmetic operations at
static shapes to C++ without contraction. Run dense networks in ORT.
A checked graph, a per-node reference and full closed-loop cold starts
are required before using any accelerated ranking. No generated code is
used during export, validation or SDK execution. Only for in-tree models.
"""
import argparse,ctypes as ct,hashlib,json,subprocess,time
from pathlib import Path
from collections import Counter
import numpy as np
import onnx,onnxruntime as ort
from onnx import helper as oh,numpy_helper as nh
C=Path('experiments/stage610')
def digest(x):
    return hashlib.sha256(x).hexdigest()
def cfg():
    o=ort.SessionOptions()
    o.intra_op_num_threads=o.inter_op_num_threads=1
    o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    o.log_severity_level=3
    return o
def session(x):
    return ort.InferenceSession(x,cfg(),providers=['CPUExecutionProvider'])
def traced(net):
    m=onnx.load_model_from_string(net)
    g=m.graph
    have=set(t.name for t in g.output)
    for n in g.node:
        for k in n.output:
            if k and k not in have:g.output.append(oh.make_empty_tensor_value_info(k))
    s=session(m.SerializeToString());outs=[t.name for t in g.output]
    def run(obs,par):
        return dict(zip(outs,s.run(None,{'obs':obs,'par':par})))
    return run
def attributes(n):
    return {t.name:oh.get_attribute_value(t) for t in n.attribute}
def factory(path):
    m=onnx.load(path);g=m.graph
    obs=np.load('experiments/stage418/s599ab/s599af.npz')['obs'][:1].astype('f')
    from .learn499 import Pool
    par=Pool(Path('experiments/s599a.json')).base[None]
    actual=traced(path.read_bytes())(obs,par)
    data={'obs':obs,'par':par,**actual}
    init={t.name:nh.to_array(t)for t in g.initializer}
    begin=0;slot={}
    for key,a in data.items():
        if a.dtype not in ('float32','bool','int64'):raise TypeError((key,a.dtype))
        if a.dtype=='int64' and abs(a).max()>=1<<24:raise ValueError((key,a))
        begin=(begin+15)//16*16
        slot[key]=[begin,list(a.shape)]
        begin+=a.size
    output=g.output[0].name
    return m,init,data,dict(inputs=['obs','par'],output=output,slots=slot,volume=begin,
        version=ort.__version__,graph=digest(path.read_bytes()))
def val(x):
    v=float(x)
    if np.isfinite(v):return '('+v.hex()+'f)'
    if np.isinf(v):return 'INFINITY' if v>0 else '(-INFINITY)'
    raise ValueError('NaN literal')
def ops(op,t):
    fn={'Abs':'fabsf','Neg':'-','Floor':'floorf','Sin':'sinf','Cos':'cosf',
        'Round':'nearbyintf','Sqrt':'sqrtf','Acos':'acosf','Not':'!'}
    binary={'Add':'+','Sub':'-','Mul':'*','Div':'/','Greater':'>','Less':'<',
        'GreaterOrEqual':'>=','LessOrEqual':'<=','Equal':'==','And':'&&','Or':'||'}
    if op in fn:return fn[op]+'('+t[0]+')'
    if op in binary:return '('+t[0]+binary[op]+t[1]+')'
    if op=='Cast':return t[0]
    if op=='Sign':return '(('+t[0]+'>0.f)-('+t[0]+'<0.f))'
    if op=='Reciprocal':return '(1.f/'+t[0]+')'
    if op=='Where':return '('+t[0]+'?'+t[1]+':'+t[2]+')'
    if op in ('Max','Min'):
        expr=t[0];cmp='>'if op=='Max'else'<'
        for x in t[1:]:expr='('+expr+cmp+x+'?'+expr+':'+x+')'
        return expr
    if op=='Pow':return 'powf('+t[0]+','+t[1]+')'
    if op=='Clip':
        a=t[0]
        if len(t)>1 and t[1]:a='('+a+'<'+t[1]+'?'+t[1]+':'+a+')'
        if len(t)>2 and t[2]:a='('+a+'>'+t[2]+'?'+t[2]+':'+a+')'
        return a
    raise NotImplementedError(op)
def regions(g):
    ns=g.node
    j=0
    dense={'Gemm','FusedGemm','MatMul','FusedMatMul','Sigmoid','Tanh','QuickGelu'}
    while j<len(ns):
        k=j+1
        first=ns[j].op_type
        if first in dense or first in ('Cos','Sin','Acos','ReduceSum','ReduceMean','Pow'):
            if first=='FusedGemm':
                # Nonlinear policy branches end with a clipped activation.
                # A regression head may end with a linear projection instead.
                # Keep each dense chain inside the original ORT kernels.
                end=next((i+1 for i in range(k,min(j+9,len(ns)))
                          if ns[i].op_type=='Tanh'),None)
                if end is not None:
                    k=end
                else:
                    while k<len(ns) and ns[k].op_type=='FusedGemm':
                        k+=1
                    if k>=len(ns) or ns[k].op_type!='Gemm':
                        raise ValueError('unexpected fused projection')
                    k+=1
            elif first=='Gemm':
                while k<len(ns) and ns[k].op_type in ('Gemm','Reshape','QuickGelu'):k+=1
            yield j,k,True
        else:yield j,k,False
        j=k
def build(path,out,optimization='1'):
    t0=time.monotonic()
    m,init,data,plan=factory(path);g=m.graph;slot=plan['slots']
    arrays={**init,**data}
    out.mkdir(parents=True,exist_ok=True)
    # ADD Eigen reductions using separate helper below.
    code=['#include <cmath>','#include <cstring>',
       'extern "C" int execute(float* __restrict v, int(*apply)(int)){']
    modules=[]
    def block(a,b):
        ns=g.node[a:b]
        names={k for n in ns for k in n.output}
        ext=list(dict.fromkeys(k for n in ns for k in n.input if k and k not in names))
        rest={k for n in [*g.node[b:]] for k in n.input}
        rest.add(plan['output'])
        ins=[k for k in ext if k not in init]
        outs=[k for n in ns for k in n.output if k in rest]
        def spec(k):
            assert data[k].dtype=='float32'
            return oh.make_tensor_value_info(k,onnx.TensorProto.FLOAT,list(data[k].shape))
        args=[t for t in g.initializer if t.name in ext]
        model=oh.make_model(oh.make_graph(list(ns),'residual',[spec(k)for k in ins],
             [spec(k)for k in outs],args),ir_version=m.ir_version,opset_imports=list(m.opset_import))
        raw=model.SerializeToString()
        key=len(modules);file=f'ort{key}.onnx'
        (out/file).write_bytes(raw)
        modules.append(dict(ins=ins,outs=outs,path=file,span=[a,b],sha=digest(raw)))
        code.append(f'if(apply({key}))return {key+1};')
    def single(node):
        op=node.op_type
        inputs=list(node.input);outs=list(node.output)
        attr=attributes(node)
        dims=[data[k].shape for k in outs]
        k0=outs[0];shape=dims[0];idx=slot[k0][0]
        def get(k):
            if not k:return np.array('')
            if k in init:
                return np.array([val(x) for x in init[k].flat],dtype=object).reshape(init[k].shape)
            return np.array([f'v[{slot[k][0]+i}]'for i in range(data[k].size)],dtype=object).reshape(data[k].shape)
        def put(k,a):
            assert a.shape==data[k].shape,(op,k,a.shape,data[k].shape)
            begin=slot[k][0]
            for i,x in enumerate(a.flat):code.append(f'v[{begin+i}]={x};')
        if op in ('Squeeze','Unsqueeze','Flatten','Reshape'):
            put(k0,get(inputs[0]).reshape(shape));return
        if op=='Concat':
            put(k0,np.concatenate([get(k)for k in inputs],axis=attr['axis']));return
        if op=='Split':
            axis=attr.get('axis',0)
            pos=np.cumsum([d[axis]for d in dims])[:-1]
            for k,x in zip(outs,np.split(get(inputs[0]),pos,axis=axis)):put(k,x)
            return
        if op=='Gather':
            put(k0,np.take(get(inputs[0]),init[inputs[1]],axis=attr.get('axis',0)));return
        if op=='Slice':
            src=get(inputs[0])
            s=[slice(None)]*src.ndim
            for start,stop,dim,step in zip(*[init[k].flat for k in inputs[1:]]):
                s[dim]=slice(start,stop,step)
            assert len(inputs)==5
            put(k0,src[tuple(s)]);return
        if op.startswith('Reduce'):
            axes=init[inputs[1]]
            src=get(inputs[0])
            assert len(axes)==1 and int(axes[0])==src.ndim-1,(node.name,src.shape,axes)
            rows=src.reshape(-1,src.shape[-1])
            for l,row in enumerate(rows):
                seq=list(row)
                if op=='ReduceMax':expr='std::fmax('*(len(seq)-1)+seq[0]+''.join(','+x+')'for x in seq[1:])
                else:
                    assert op in ('ReduceSum','ReduceMean')
                    expr='('+'+'.join(seq)+')'
                    if op=='ReduceMean':expr+='/'+val(len(seq))
                code.append(f'v[{idx+l}]={expr};')
            return
        mats=[get(k)for k in inputs]
        n=data[k0].size
        assert len(outs)==1
        if n>384 and all((not k)or arrays[k].size==1 or k in data and arrays[k].shape==shape for k in inputs):
            t=[f'v[{slot[k][0]}+i]'if z.size>1 else z.item()for z,k in zip(mats,inputs)]
            expr=ops(op,t)
            code.append(f'for(int i=0;i<{n};++i)v[{idx}+i]={expr};')
        else:
            for l,t in enumerate(zip(*(x.flat for x in np.broadcast_arrays(*mats)))):
                expr=ops(op,t)
                if op=='Cast' and data[k0].dtype=='int64':expr='(int64_t)('+expr+')'
                code.append(f'v[{idx+l}]={expr};')
    head=code[:2]+['#include <Eigen/Core>','static float __attribute__((noinline)) sum_axis(const float* x,int n){return Eigen::Map<const Eigen::ArrayXf>(x,n).sum();}'];del code[:]
    pieces=[]
    def cut():
        name='frame_'+str(len(pieces))
        head.append(f'static __attribute__((noinline)) int {name}(float* __restrict v, int(*apply)(int)){{')
        head.extend(code)
        head.append('return 0;}')
        pieces.append(f'if((rc={name}(v,apply)))return rc;')
        code.clear()
    for a,b,external in regions(g):
        if len(code)>470:cut()
        code.append(f'// {a} {g.node[a].op_type}')
        item=g.node[a];kind=item.op_type
        if kind=='Pow' and item.input[1] in init and float(init[item.input[1]])==3:
            src=slot[item.input[0]][0]
            base=slot[item.output[0]][0]
            for i in range(data[item.output[0]].size):
                code.append(f'v[{base+i}]=v[{src+i}]*v[{src+i}]*v[{src+i}];')
            continue
        if kind in ('ReduceSum','ReduceMean') and data[item.input[0]].dtype==np.float32:
            src=slot[item.input[0]][0]
            base=slot[item.output[0]][0]
            inp=data[item.input[0]]
            assert int(init[item.input[1]][0])==inp.ndim-1
            n=inp.shape[-1]
            for i in range(inp.size//n):
                q=src+i*n
                expr=f'sum_axis(v+{q},{n})'
                if n==4:expr=f'((v[{q}]+v[{q+2}])+(v[{q+1}]+v[{q+3}]))'
                if n==2:expr=f'(v[{q}]+v[{q+1}])'
                if kind=='ReduceMean':expr+='/'+val(n)
                code.append(f'v[{base+i}]={expr};')
            continue
        if kind in ('Cos','Acos','Sin')and data[item.input[0]].size<4:external=False
        if external and all(data[k].dtype==np.float32 for n in g.node[a:b] for k in n.output):block(a,b)
        else:single(g.node[a])
    cut()
    code=head+['extern "C" int execute(float* __restrict v, int(*apply)(int)){int rc;']+pieces+['return 0;}']
    src=out/'model.cpp';src.write_text('#include <cstdint>\n'+'\n'.join(code)+'\n')
    plan['modules']=modules;plan['compiler']=digest(Path(__file__).read_bytes())
    plan['cpp']=digest(src.read_bytes())
    (out/'spec.json').write_text(json.dumps(plan))
    print('generate',plan['volume'],len(modules),len(code),src.stat().st_size,round(time.monotonic()-t0,2),flush=True)
    subprocess.run(['g++','-std=c++17','-I/usr/include/eigen3','-DEIGEN_DONT_PARALLELIZE','-O'+optimization,'-fPIC','-shared','-fno-math-errno',
              '-ffp-contract=off','-fno-trapping-math',str(src),'-o',str(out/'model.so')],check=True)
    print('compiled',time.monotonic()-t0,flush=True)

class Engine:
    def __init__(self,folder):
        plan=json.loads((folder/'spec.json').read_bytes())
        if ort.__version__!=plan['version']:raise ValueError('ORT version')
        self.spec=plan
        self.lib=ct.CDLL(str((folder/'model.so').absolute()))
        self.fn=self.lib.execute
        fn=ct.CFUNCTYPE(ct.c_int,ct.c_int)
        self.fn.argtypes=[ct.c_void_p,fn]
        self.fn.restype=ct.c_int
        mem=np.zeros(plan['volume']+16,'f')
        off=(-mem.ctypes.data%64)//4
        self.buf=mem[off:off+plan['volume']]
        self.ptr=ct.c_void_p(self.buf.ctypes.data)
        self.views={k:self.buf[i:i+int(np.prod(d))].reshape(d)for k,(i,d)in plan['slots'].items()}
        self.obs=self.views['obs'];self.par=self.views['par'];self.out=self.views[plan['output']]
        self.calls=[]
        for op in plan['modules']:
            blob=(folder/op['path']).read_bytes()
            assert digest(blob)==op['sha']
            engine=session(blob)
            inputs={k:self.views[k]for k in op['ins']}
            outputs=[self.views[k]for k in op['outs']]
            self.calls.append((engine,inputs,outputs))
        self.callback=fn(self.call)
    def call(self,key):
        try:
            s,x,y=self.calls[key]
            z=s.run(None,x)
            for a,b in zip(y,z):a[:]=b
            return 0
        except Exception as e:
            self.error=e
            return 1
    def run(self,unused,feed):
        self.obs[:]=feed['obs'];self.par[:]=feed['par']
        rc=self.fn(self.ptr,self.callback)
        if rc!=0:raise ValueError(rc)from self.error
        return [self.out.copy()]

def check(out,limit=4,skip=43):
    from .learn499 import Pool
    src=C/'fast.onnx';raw=src.read_bytes()
    engine=Engine(out)
    assert engine.spec['graph']==digest(raw)
    oracle=traced(raw)
    parent=session(raw)
    g=onnx.load(src).graph
    omit={i for u in engine.spec['modules'] for i in range(*u['span'])}
    observations=np.load('experiments/stage418/s599ab/s599af.npz')['obs'].astype('f')
    params=Pool(Path('experiments/s599a.json')).base[None]
    total=Counter()
    for it,x in enumerate(observations[::skip][:limit]):
        feed={'obs':x[None],'par':params}
        a=oracle(**feed);a.update(feed)
        v=engine.run(None,feed)[0];y=parent.run(None,feed)[0]
        assert np.array_equal(a['actions'],y)
        mask={key:np.array_equal(arr,engine.views[key],equal_nan=True)for key,arr in a.items()}
        b=Counter();isolated=Counter()
        for j,n in enumerate(g.node):
            if j in omit:continue
            for key in n.output:
                z=a[key];m=engine.views[key]
                if mask[key]:continue
                b[n.op_type]+=1
                if all(mask.get(k,True)for k in n.input):
                    if it==0 and isolated[n.op_type]<2:
                        print(j,n.op_type,n.name,z.shape,'max',abs(z.astype('d')-m).max(),
                            z.flatten()[:4],m.flatten()[:4],flush=True)
                    isolated[n.op_type]+=1
        total.update(isolated)
        print(it,'nodes mismatched',sum(b.values()),'leaf',dict(isolated),'end',np.count_nonzero(y!=v),abs(y-v).max(),flush=True)
    print('all',total)
    hit=mx=0;start=time.monotonic()
    preds=[]
    for x in observations:
        feed['obs']=x[None]
        preds.append(engine.run(None,feed)[0])
    print('compiled us per call',1.e6*(time.monotonic()-start)/len(preds),flush=True)
    start=time.monotonic()
    for x,v in zip(observations,preds):
        feed['obs']=x[None];ref=parent.run(None,feed)[0]
        if np.any(v!=ref):
            hit+=1;mx=max(mx,abs(v-ref).max())
    print('reference us per call',1.e6*(time.monotonic()-start)/len(preds),'different',hit,mx,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--make',action='store_true')
    p.add_argument('--level',default='1');p.add_argument('--limit',type=int,default=3)
    p.add_argument('--stride',type=int,default=43)
    a=p.parse_args();folder=C/a.name
    if a.make:build(C/'fast.onnx',folder,a.level)
    check(folder,a.limit,a.stride)
