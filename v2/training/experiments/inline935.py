"""Generate an optional, fixed-shape CPU actor for local S10 replay.

Read only the in-tree ONNX policy after the SDK runtime has applied its
usual extended optimizations. The graph already has static shapes. Keep
both If operations and all three control paths. The instrumented, flattened
graph is solely for locating tensors. It is never used for control.
The C++ evaluator leaves all dense layers, transcendental functions and
larger floating point reductions in the SDK kernels. No fast-math or FMA.
"""
import argparse,json,subprocess,time,os,hashlib
from pathlib import Path
from copy import deepcopy
import numpy as np
import onnx
from onnx import helper as oh,numpy_helper as nh
from .axis759 import val,ops,attributes,digest,session

def require(test,label):
    if not test:raise ValueError(label)

def factory(path):
    m=onnx.load(path);g=m.graph
    require([a.name for a in g.input]==['obs'] and [a.name for a in g.output]==['actions'],'interface')
    blank=deepcopy(g)
    del g.node[:];del g.initializer[:];del g.value_info[:]
    events={};ident=[]
    def add(scope,names,pre):
        local=dict(names);defined=set()
        def label(name):
            require(name not in defined and name,'ambiguous tensor name '+name)
            defined.add(name)
            local[name]=pre+name
            return local[name]
        for a in scope.initializer:
            q=g.initializer.add();q.CopyFrom(a);q.name=label(a.name)
        for field in scope.node:
            if field.op_type=='If':
                test=local[field.input[0]]
                attrs=attributes(field)
                require(len(field.output)==1 and set(attrs)=={'then_branch','else_branch'},'branch structure')
                def event(code):
                    events.setdefault(len(g.node),[]).append([code,test])
                event('open')
                left=add(attrs['then_branch'],local,pre+'yes_')
                event('else')
                right=add(attrs['else_branch'],local,pre+'no_')
                event('close')
                name=label(field.output[0])
                ident.append((left,right,name))
                g.node.append(oh.make_node('Where',[test,left,right],[name],name='merge_'+name))
            else:
                n=g.node.add();n.CopyFrom(field)
                n.name='op_'+str(len(g.node))
                for i,k in enumerate(field.input):
                    if k:n.input[i]=local[k]
                for i,k in enumerate(field.output):
                    n.output[i]=label(k)
        require(len(scope.output)==1,'one result')
        return local[scope.output[0].name]
    add(blank,{'obs':'obs'},'')
    require(len(ident)==2,'two levels of selection')
    require(all(not e[0]=='close' or g.node[i].op_type=='Where'
                for i,seq in events.items()for e in seq),'branch closing')
    traced=deepcopy(m);h=traced.graph
    for n in g.node:
        for k in n.output:
            if k and k!='actions':h.output.append(oh.make_empty_tensor_value_info(k))
    obs=np.zeros((1,57),'f');obs[0,5]=-1;obs[0,7]=.05
    trace=session(traced.SerializeToString())
    actual=dict(zip([o.name for o in h.output],trace.run(None,{'obs':obs})))
    data={'obs':obs,**actual}
    init={t.name:nh.to_array(t)for t in g.initializer}
    begin=0;slot={}
    for key,a in data.items():
        require(a.dtype in ('float32','bool','int64','int32'),(key,a.dtype))
        if a.dtype in ('int64','int32'):require(abs(a).max()<1<<24,(key,a))
        begin=(begin+15)//16*16
        slot[key]=[begin,list(a.shape)]
        begin+=a.size
    for seq in events.values():
        for _,test in seq:require(data[test].dtype==bool and data[test].size==1,test)
    for left,right,result in ident:
        require(all(data[s].shape==(1,16)for s in (left,right,result)),result)
    return m,init,data,dict(inputs=['obs'],output='actions',slots=slot,volume=begin,
        version='1.22.0',graph=digest(path.read_bytes())),events

def regions(g):
    dense={'FusedGemm','Gemm','Tanh','Sigmoid','MatMul','FusedMatMul','QuickGelu'}
    j=0
    while j<len(g.node):
        k=j+1;op=g.node[j].op_type
        if op in dense:
            while k<len(g.node)and g.node[k].op_type in dense:k+=1
        yield j,k,op in dense or op in ('Cos','Sin','Acos','Pow','ReduceSum','ReduceMean')
        j=k
def build(path,out):
    t0=time.monotonic()
    m,init,data,plan,events=factory(path);g=m.graph;slot=plan['slots']
    arrays={**init,**data}
    out.mkdir(parents=True,exist_ok=False)
    code=[];tables=[];known={}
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
            if a.size>=8:
                raw=a.flat[0]
                if raw.startswith('v['):
                    offset=int(raw[2:-1])
                    if all(x==f'v[{offset+i}]'for i,x in enumerate(a.flat)):
                        code.append(f'std::memcpy(v+{begin},v+{offset},{a.size}*sizeof(float));')
                        return
            for i,x in enumerate(a.flat):code.append(f'v[{begin+i}]={x};')
        if op=='Shape':
            require(attr.get('start',0)==0 and 'end'not in attr,node.name)
            put(k0,np.array([val(x)for x in arrays[inputs[0]].shape]));return
        if op=='Expand':
            require(inputs[1] in init or any(w.op_type=='Shape' and inputs[1] in w.output for w in g.node),node.name)
            put(k0,np.broadcast_to(get(inputs[0]),shape));return
        if op in ('Identity','Squeeze','Unsqueeze','Flatten','Reshape'):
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
            start,end=(init[k].ravel() for k in inputs[1:3])
            axes=init[inputs[3]].ravel() if len(inputs)>3 and inputs[3] else np.arange(len(start))
            stride=init[inputs[4]].ravel() if len(inputs)>4 and inputs[4] else np.ones_like(start)
            for start,stop,dim,step in zip(start,end,axes,stride,strict=True):
                s[dim]=slice(start,stop,step)
            put(k0,src[tuple(s)]);return
        if op.startswith('Reduce'):
            axes=init[inputs[1]]
            src=get(inputs[0])
            assert len(axes)==1 and int(axes[0])==src.ndim-1,(node.name,src.shape,axes)
            rows=src.reshape(-1,src.shape[-1])
            for l,row in enumerate(rows):
                seq=list(row)
                if op=='ReduceMax':expr='std::fmax('*(len(seq)-1)+seq[0]+''.join(','+x+')'for x in seq[1:])
                elif op=='ReduceMin':expr='std::fmin('*(len(seq)-1)+seq[0]+''.join(','+x+')'for x in seq[1:])
                else:
                    assert op in ('ReduceSum','ReduceMean')
                    expr='('+'+'.join(seq)+')'
                    if op=='ReduceMean':expr+='/'+val(len(seq))
                code.append(f'v[{idx+l}]={expr};')
            return
        mats=[get(k)for k in inputs]
        n=data[k0].size
        assert len(outs)==1
        if n>=12 and op!='Cast' and all(not k or arrays[k].size in (1,n) for k in inputs):
            # These long operations are mostly selecting an entire parameter
            # vector or weighting it by a scalar. Preserve the original f32
            # order while running one compact loop per operation.
            t=[]
            for z,k in zip(mats,inputs):
                if z.size==1:
                    t.append(z.item())
                elif k in init:
                    values=tuple(z.flat)
                    if values not in known:
                        symbol='coeff'+str(len(known))
                        known[values]=symbol
                        tables.append('alignas(64) static constexpr float '+symbol+'[]={')
                        tables.extend(','.join(values[i:i+24])+',' for i in range(0,len(values),24))
                        tables.append('};')
                    t.append(known[values]+'[i]')
                else:t.append(f'v[{slot[k][0]}+i]')
            require(all(z.size in (1,n)for z in mats),node.name)
            require(np.broadcast_shapes(*(z.shape for z in mats))==shape,node.name)
            expr=ops(op,t)
            code.append(f'for(int i=0;i<{n};++i)v[{idx}+i]={expr};')
        else:
            for l,t in enumerate(zip(*(x.flat for x in np.broadcast_arrays(*mats)))):
                expr=ops(op,t)
                if op=='Cast' and data[k0].dtype=='int64':expr='(int64_t)('+expr+')'
                code.append(f'v[{idx+l}]={expr};')
    head=['#include <cmath>','#include <cstring>']
    pieces=[]
    def cut():
        name='frame_'+str(len(pieces))
        head.append(f'static __attribute__((noinline)) int {name}(float* __restrict v, int(*apply)(int)){{')
        head.extend(code)
        head.append('return 0;}')
        pieces.append(f'if((rc={name}(v,apply)))return rc;')
        code.clear()
    for a,b,external in regions(g):
        if a in events:
            cut()
            for what,test in events[a]:
                cond=slot[test][0]
                pieces.append(dict(open='if(v[%d]){'%cond,**{'else':'}else{','close':'}'})[what])
        if len(code)>380:cut()
        code.append(f'// {a} {g.node[a].op_type}')
        item=g.node[a];kind=item.op_type
        if kind in ('ReduceSum','ReduceMean') and data[item.input[0]].dtype==np.float32:
            inp=data[item.input[0]]
            n=inp.shape[-1]
            require(len(item.input)==2 and list(init[item.input[1]])==[inp.ndim-1],item.name)
            if n in (2,4):
                src=slot[item.input[0]][0]
                base=slot[item.output[0]][0]
                for i in range(inp.size//n):
                    q=src+i*n
                    if n==4:expr=f'((v[{q}]+v[{q+2}])+(v[{q+1}]+v[{q+3}]))'
                    if n==2:expr=f'(v[{q}]+v[{q+1}])'
                    if kind=='ReduceMean':expr+='/'+val(n)
                    code.append(f'v[{base+i}]={expr};')
                continue
        if external and all(data[k].dtype==np.float32 for n in g.node[a:b] for k in n.output):block(a,b)
        else:single(g.node[a])
    cut()
    code=tables+head+['extern "C" int fast935_execute(float* __restrict v, int(*apply)(int)){int rc;']+pieces+['return 0;}']
    src=out/'model.cpp';src.write_text('#include <cstdint>\n'+'\n'.join(code)+'\n')
    plan['modules']=modules;plan['compiler']=digest(Path(__file__).read_bytes())
    plan['cpp']=digest(src.read_bytes())
    (out/'spec.json').write_text(json.dumps(plan))
    print('generate',plan['volume'],len(modules),len(code),src.stat().st_size,round(time.monotonic()-t0,2),flush=True)
    return plan
