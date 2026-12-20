"""Remove unused, scalar, fixed-axis split outputs before conditional export.

A split of float rows into single columns followed by a concatenation of
those exact columns can be expressed as Gather. A second Gather retains
the columns still required as scalar tensors. No float expressions change.
Reject unrecognized data flow and validate both graphs with the ONNX checker.
"""
import argparse, json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as oh, numpy_helper as nh
from . import split491 as conditional
from .split491 import check, branch, digest, write

def axis(n):
    opts={a.name:oh.get_attribute_value(a) for a in n.attribute}
    check(set(opts)=={'axis'} and opts['axis']==1, (n.name,opts))

def sparse(source):
    m=onnx.load_model_from_string(source)
    onnx.checker.check_model(m,full_check=True)
    g=m.graph
    inner=branch(g.node[-1],'else')
    ns=list(inner.node)
    d={o:n for n in [*g.node[:-1],*ns] for o in n.output}
    check(not inner.initializer and not inner.value_info,'local tensors')
    check(all(not any(a.type==onnx.AttributeProto.GRAPH for a in n.attribute)for n in ns),'nested block')
    split={n.name:n for n in ns if n.op_type=='Split'and len(n.output)>500}
    check(len(split)>=2, 'expected wide parameter blocks')
    for n in split.values():
        axis(n)
        check(len(n.input)==2,'dynamic split')
        sizes=d[n.input[1]]
        check(sizes.op_type=='Constant'and len(sizes.attribute)==1, 'split sizes')
        a=nh.to_array(sizes.attribute[0].t)
        check(a.shape==(len(n.output),)and np.all(a==1)and a.dtype==np.int64,'unsupported widths')
    cols={o:(n.name,i)for n in split.values()for i,o in enumerate(n.output)}
    counts={}
    def indices(values,label):
        key='columns491_'+label
        check(key not in d,key)
        g.initializer.append(nh.from_array(np.array(values,dtype=np.int64),key))
        return key
    # Replace only homogeneous single-column concatenations.
    for i,n in enumerate(ns):
        if n.op_type!='Concat' or len(n.input)<=8 or not all(s in cols for s in n.input):continue
        owners={cols[s][0] for s in n.input}
        if len(owners)!=1:continue
        axis(n)
        owner=split[owners.pop()]
        col=indices([cols[s][1] for s in n.input],'cat'+str(i))
        counts[n.name]=len(n.input)
        ns[i]=oh.make_node('Gather',[owner.input[0],col],list(n.output),axis=1,name=n.name+'_gather')
    live={o.name for o in inner.output}
    keep=[];used={}
    for n in reversed(ns):
        if not live.intersection(n.output):continue
        if n.name in split:
            selected=[i for i,k in enumerate(n.output) if k in live]
            new=[n.output[i]for i in selected]
            check(0<len(selected)<=len(n.output),'width')
            label='split'+str(len(used))
            used[n.name]=[len(n.output),len(new)]
            col=indices(selected,label+'_index')
            sizes=indices([1]*len(new),label+'_size')
            tmp=n.output[0]+'_selected'
            keep.append(oh.make_node('Split',[tmp,sizes],new,name=n.name,axis=1))
            keep.append(oh.make_node('Gather',[n.input[0],col],[tmp],name=n.name+'_gather',axis=1))
            live.add(n.input[0])
        else:
            keep.append(n)
            live.update(n.input)
    del inner.node[:]
    inner.node.extend(reversed(keep))
    onnx.checker.check_model(m,full_check=True)
    data=m.SerializeToString()
    return data,dict(input_bytes=len(source),source_sha256=digest(source),split=used,concat=counts,
                     sparse_sha256=digest(data))

def make(source):
    a,info=sparse(source)
    data,report=conditional.make(a)
    info.update(branch=report,bytes=len(data),sha256=digest(data))
    return data,info

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('policy',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    arg=p.parse_args()
    data,meta=make(arg.policy.read_bytes())
    summary=(json.dumps(meta,indent=2,sort_keys=True)+'\n').encode()
    write(arg.out,data,arg.verify)
    write(arg.out.with_suffix('.graph.json'),summary,arg.verify)
    print(meta['sha256'],arg.out)

if __name__=='__main__':main()
