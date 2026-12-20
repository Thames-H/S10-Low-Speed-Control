"""Specialize the fixed shape S10 graph on the existing support predicate.

The source contains a shortcut to the original actor and a single graph
for both slow motion and post-command support. Split only that second
graph. The controlling predicate, all arithmetic and the actor input
format are retained. Before rewriting, exhaust the Boolean combinations
of all relevant support choices. If a guard cannot be established the
export is rejected. The graph is experimental until both runtimes and
closed-loop traces have been checked separately.
"""
import argparse,hashlib,itertools,json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import onnx
from onnx import helper as oh

def check(value,label):
    if not value:raise ValueError(str(label))

def tensor(name):return oh.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[1,16])

def digest(data):return hashlib.sha256(data).hexdigest()

def branch(node,key):
    values=[x.g for x in node.attribute if x.name==key+'_branch']
    check(len(values)==1,key)
    return values[0]

def inputs(n):return [s for s in n.input if s]

def make(source):
    model=onnx.load_model_from_string(source)
    onnx.checker.check_model(model,full_check=True)
    root=model.graph
    check(len(root.input)==len(root.output)==1 and root.input[0].name=='obs'and root.output[0].name=='actions','interface')
    old=root.node[-1];check(old.op_type=='If'and old.output[0]=='actions','factory branch')
    inner=branch(old,'else')
    direct=branch(old,'then')
    check(len(direct.node)==1 and direct.node[0].op_type=='Identity','factory identity')
    check(not inner.initializer and not inner.input and len(inner.output)==1,'capture scope')
    check(all(not any(a.type==onnx.AttributeProto.GRAPH for a in n.attribute)for n in inner.node),'nested graph')
    stock=direct.node[0].input[0]
    output=inner.output[0].name
    allnodes=[*root.node[:-1],*inner.node]
    d={o:n for n in allnodes for o in n.output}
    check(len(d)==sum(len(n.output) for n in allnodes),'not SSA')
    top={s for n in root.node[:-1]for s in n.output}
    choose='/recovery/Where_5_output_0'
    check(d[choose].op_type=='Where','unknown support')
    alt,side,main=d[choose].input
    check(d[side].op_type==d[main].op_type=='Where','unknown choice')
    lateral=d[side].input[0];regular=d[main].input[0]
    # The optional half-speed calibration adds two selection nodes.
    # Derive the common fallback by graph identity and prove the release
    # selector and final output agree with it on every support branch.
    pre=d[side].input[2]
    check(d[main].input[2]==pre and d[pre].op_type=='Where','missing fallback')
    joins=[n for n in root.node if n.op_type=='Or' and n.input[0]==d[pre].input[0]]
    check(len(joins)==1,'ambiguous release node')
    join=joins[0]
    check(join.op_type=='Or'and d[pre].input[0]==join.input[0],'release logic')
    applied=join.input[1]
    check(stock in top and applied in top and pre not in top,'unknown capture')
    tests=[alt,lateral,regular]
    # A lateral landing can be followed by an additional unloaded roll.
    # The last OR of the support guard and the action chooser must share
    # the very same scalar condition. Enumerate both outcomes explicitly.
    extension='/recovery/Where_6_output_0'
    check(extension in d and d[extension].op_type=='Where','missing exit chooser')
    release=d[extension].input[0]
    check(d[applied].op_type=='Or' and release in d[applied].input,'unexpected landing extension')
    tests.append(release)
    if '/recovery/settle/And_8_output_0' in d:
        tests.append('/recovery/settle/And_8_output_0')
    check(len(set(tests))==len(tests)and all(t in top for t in tests),'guard identities')
    # The facts refer to scalar booleans. Other terms remain unknown. A
    # false operand of And, or a true operand of Or, is sufficient.
    count=0
    for row in itertools.product((False,True),repeat=len(tests)):
        facts=dict(zip(tests,row))
        @lru_cache(None)
        def known(name):
            if name in facts:return facts[name]
            if name not in d:return None
            n=d[name];op=n.op_type
            if op=='Not':
                value=known(n.input[0])
                return None if value is None else not value
            if op not in ('And','Or'):return None
            left,right=map(known,n.input)
            if op=='And':
                if left is False or right is False:return False
                if left is True and right is True:return True
            else:
                if left is True or right is True:return True
                if left is False and right is False:return False
            return None
        @lru_cache(None)
        def pick(s):
            if s not in d or d[s].op_type!='Where':return s
            flag,t,f=d[s].input
            mode=known(flag)
            return s if mode is None else pick(t if mode else f)
        @lru_cache(None)
        def depends(s):
            if s==pre:return True
            if s not in d or s in top:return False
            u=pick(s)
            if u!=s:return depends(u)
            return any(depends(t)for t in inputs(d[s]))
        active=known(applied)
        check(active is not None,(row,'ambiguous support'))
        if active:
            check(not depends(output),(row,'support reads fallback'))
        else:
            check(pick(output)==pre,(row,'low branch changed',pick(output)))
        count+=1
    def block(name,target,sub):
        live={target};nodes=[]
        for n in reversed(inner.node):
            if any(k in live for k in n.output):
                check(not any(s in sub for s in n.output),n.name)
                node=deepcopy(n)
                for j,s in enumerate(node.input):
                    if s in sub:node.input[j]=sub[s]
                live.update(inputs(node));nodes.append(node)
        nodes.reverse()
        local={s for n in nodes for s in n.output}
        check(target in local and pre not in sub.keys()&live,'unexpected link')
        # Keep names distinct even between sibling subgraphs. References
        # to parent initializers and external activations are not renamed.
        ren={v:'split_'+name+'_'+str(idx)for idx,v in enumerate(sorted(local))}
        for j,n in enumerate(nodes):
            for seq in [n.input,n.output]:
                for i,s in enumerate(seq):
                    if s in ren:seq[i]=ren[s]
            n.name='split_'+name+'/'+str(j)
        return oh.make_graph(nodes,name,[],[tensor(ren[target])])
    fast=block('slow',pre,{})
    support=block('support',output,{pre:stock})
    check(len(fast.node)<len(inner.node)and len(support.node)<len(inner.node),'no reduction')
    result=oh.make_graph([
        oh.make_node('Squeeze',[applied],['split_active'],name='split_active_flag'),
        oh.make_node('If',['split_active'],['split_actions'],then_branch=support,else_branch=fast,
                     name='split_support_if')],'selected',[],[tensor('split_actions')])
    info=dict(source_sha256=digest(source),original_inner=len(inner.node),prefix=len(root.node),
              slow=len(fast.node),transfer=len(support.node),guard=applied,facts=tests,combinations=count)
    inner.CopyFrom(result)
    onnx.checker.check_model(model,full_check=True)
    data=model.SerializeToString()
    info['sha256']=digest(data)
    return data,info

def write(file,data,verify):
    if verify or file.is_file():
        check(file.read_bytes()==data,file)
    else:
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('xb')as out:out.write(data)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('policy',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    check(args.out.suffix=='.onnx'and args.policy.resolve()!=args.out.resolve(),'distinct output')
    data,meta=make(args.policy.read_bytes())
    write(args.out,data,args.verify)
    write(args.out.with_suffix('.json'),(json.dumps(meta,indent=2)+'\n').encode(),args.verify)
    print(meta,flush=True)

if __name__=='__main__':main()
