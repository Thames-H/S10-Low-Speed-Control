"""Skip low-speed computations on the factory path in the 1x57 SDK model.

Only the final eager Where becomes an ONNX If. Its predicate and the
factory action remain in the parent graph. Require exact CPU output parity
on the supplied replay observations and seeded test vectors.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import onnx
from onnx import helper as oh
import baseline as b

def observation_slices(nodes):
    """Compose positive-stride feature slices of the fixed 1x57 input.

    Do this on the original flat graph. Otherwise some runtimes try to
    rewrite a slice in the parent while it is read in the child branch.
    """
    spans={'obs':range(57)}
    integers={}
    result=[]
    for index,node in enumerate(nodes):
        if node.op_type=='Constant' and node.attribute[0].name=='value':
            arr=onnx.numpy_helper.to_array(node.attribute[0].t)
            if arr.shape==(1,) and arr.dtype==np.int64:
                integers[node.output[0]]=int(arr[0])
        if (node.op_type=='Slice' and len(node.input)==5 and node.input[0] in spans
                and all(x in integers for x in node.input[1:])):
            begin,end,axis,step=(integers[x] for x in node.input[1:])
            if axis==1 and step>0:
                span=spans[node.input[0]][begin:end:step]
                spans[node.output[0]]=span
                if node.input[0]!='obs' and len(span):
                    node.input[0]='obs'
                    for j,num in ((1,span.start),(2,span[-1]+1),(4,span.step)):
                        name=f's10_index_{index}_{j}'
                        value=onnx.numpy_helper.from_array(np.array([num],dtype=np.int64))
                        result.append(oh.make_node('Constant',[],[name],value=value))
                        node.input[j]=name
        result.append(node)
    return result

def common_expressions(nodes,graph):
    """Merge exact repeated expressions before splitting the two subgraphs.

    No reassociation or approximations. The SDK actor and residual have
    many identical slices of the observation. A runtime can only remove
    some duplicates once those references are captured by an ONNX If.
    """
    seen={}
    aliases={}
    keep=[]
    weights={}
    for param in graph.initializer:
        copy=onnx.TensorProto()
        copy.CopyFrom(param)
        copy.ClearField('name')
        raw=copy.SerializeToString()
        if raw in weights:
            aliases[param.name]=weights[raw]
        else:
            keep.append(param)
            weights[raw]=param.name
    del graph.initializer[:]
    graph.initializer.extend(keep)
    saved=[]
    for node in nodes:
        for j,x in enumerate(node.input):
            node.input[j]=aliases.get(x,x)
        if node.op_type=='Identity' and node.output[0]!='actions':
            aliases[node.output[0]]=node.input[0]
            continue
        if (node.domain not in ('','ai.onnx') or len(node.output)!=1 or
            node.op_type not in ('Abs','Add','And','Cast','Clip','Concat','Constant',
                'Cos','Div','Equal','Floor','Gather','Greater','GreaterOrEqual',
                'Less','LessOrEqual','Max','Min','Mul','Neg','Not','Or','Pow',
                'ReduceMax','ReduceMean','ReduceSum','Reshape','Round','Shape',
                'Sign','Sin','Slice','Sqrt','Squeeze','Sub','Transpose','Unsqueeze',
                'Where') or node.output[0]=='actions'):
            saved.append(node)
            continue
        key=(node.domain,node.op_type,tuple(node.input),
             tuple(a.SerializeToString() for a in node.attribute))
        if key in seen:
            aliases[node.output[0]]=seen[key]
        else:
            seen[key]=node.output[0]
            saved.append(node)
    live={'actions'}
    needed=[]
    for node in reversed(saved):
        if any(out in live for out in node.output):
            live.update(node.input)
            needed.append(node)
    return list(reversed(needed))

def optimize(source,out,deduplicate=False):
    model=onnx.load(source)
    graph=model.graph
    nodes=list(graph.node)
    if deduplicate:nodes=common_expressions(observation_slices(nodes),graph)
    last=nodes.pop()
    if last.op_type!='Where' or last.output[0]!='actions':
        raise ValueError('Expected a single outer choice between original and candidate')
    test,original,blend=list(last.input)
    # Compute the transitive set of data dependencies of the predicate and
    # the original trained actor. The other nodes only serve the low branch.
    outer=set();required={test,original}
    for i in reversed(range(len(nodes))):
        if set(nodes[i].output)&required:
            required.update(nodes[i].input)
            outer.add(i)
    first=[nodes[i] for i in range(len(nodes)) if i in outer]
    second=[nodes[i] for i in range(len(nodes)) if i not in outer]
    def tensor(name):return oh.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[1,16])
    shortcut=oh.make_graph([oh.make_node('Identity',[original],['untouched'])],'factory',[],[tensor('untouched')])
    body=oh.make_graph(second,'locomotion',[],[tensor(blend)])
    del graph.node[:]
    graph.node.extend(first)
    graph.node.extend([oh.make_node('Squeeze',[test],['use_factory']),
                       oh.make_node('If',['use_factory'],['actions'],then_branch=shortcut,else_branch=body)])
    onnx.checker.check_model(model,full_check=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,out)
    return (len(first)+2,len(second))

def verify(source,out,folders):
    reference=b.policy_session(source);fast=b.policy_session(out)
    rng=np.random.default_rng(650)
    obs=rng.uniform(-1.,1.,(1200,57)).astype('f')
    obs[:,5]=-1.
    obs[:,3:5]*=.04
    obs[100:800,6:9]*=.12
    obs[800:,6:9]=np.eye(3,dtype='f')[np.arange(400)%3]*np.linspace(.0,.27,400)[:,None]
    obs[900::2,3]=.4
    samples=[obs]
    for folder in folders:
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as f:
                if 'obs' in f:samples.append(f['obs'])
    X=np.vstack(samples)
    def pred(session):return np.vstack([session.run(None,{'obs':o[None]})[0] for o in X])
    y,z=pred(reference),pred(fast)
    peak=float(np.max(abs(y-z)))
    if not np.isfinite(z).all() or not np.array_equal(y,z):raise AssertionError(('changed actions',peak))
    return len(X),peak

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--policy',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--traces',type=Path,nargs='*',default=[])
    ap.add_argument('--deduplicate',action='store_true')
    args=ap.parse_args()
    if args.policy.resolve()==args.out.resolve():raise ValueError('Use different file names')
    details=json.loads(args.policy.with_suffix('.json').read_text())
    assert details['policy_sha256']==hashlib.sha256(args.policy.read_bytes()).hexdigest()
    counts=optimize(str(args.policy),args.out,args.deduplicate)
    n,peak=verify(args.policy,args.out,args.traces)
    details['shortcut']=dict(parent_nodes=counts[0],low_speed_nodes=counts[1],samples=n,max_abs_diff=peak,
                             source_sha256=details['policy_sha256'],runtime=b.runtime_version(),
                             deduplicate=args.deduplicate)
    details['policy_sha256']=hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix('.json').write_text(json.dumps(details,indent=2)+'\n')
    print('Saved',args.out,details['shortcut'],details['policy_sha256'],flush=True)
if __name__=='__main__':main()
