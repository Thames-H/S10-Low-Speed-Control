"""Keep the small-motion branch at its original ONNX nesting depth.

Dispatch to the gait if both the stock and support shortcuts are false.
The remaining two-way test chooses stock first, as in the original graph.
The stock path and the transfer path use the same upstream signals.
"""
from pathlib import Path
import argparse,json
from copy import deepcopy
import onnx
from onnx import helper as oh
from .split491 import branch,check,digest,tensor,write
from .compact491 import sparse
from . import split690 as conditional

def compact(blob):
    source,info=sparse(blob)
    data,report=conditional.make(source)
    info.update(branch=report,bytes=len(data),sha256=digest(data))
    return data,info

def lift(blob):
    net=onnx.load_model_from_string(blob)
    g=net.graph
    first=g.node[-1]
    check(first.op_type=='If'and first.input[0]=='use_factory','stock flag')
    stock=deepcopy(branch(first,'then'))
    second=branch(first,'else')
    check(len(second.node)==2 and second.node[0].op_type=='Squeeze','support flag')
    trigger=deepcopy(second.node[0])
    gate=second.node[1]
    check(gate.op_type=='If' and gate.input[0]==trigger.output[0],'contact predicate')
    transfer=deepcopy(branch(gate,'then'))
    motion=deepcopy(branch(gate,'else'))
    select=oh.make_node('If',['use_factory'],['other_ctl'],then_branch=stock,
              else_branch=transfer,name='select_factory')
    other=oh.make_graph([select],'alternative',[],[tensor('other_ctl')])
    decide=oh.make_node('Or',['use_factory',trigger.output[0]],['bypass_motion'],name='bypass_motion_flag')
    code=oh.make_node('If',['bypass_motion'],['actions'],then_branch=other,else_branch=motion,
              name='select_motion')
    del g.node[-1]
    g.node.extend([trigger,decide,code])
    onnx.checker.check_model(net,full_check=True)
    return net.SerializeToString()
def make(blob):
    compacted,info=compact(blob)
    data=lift(compacted)
    info.update(unswitched=info['sha256'],bytes=len(data),sha256=digest(data),motion_first=True)
    return data,info
def build(source,target,verify):
    check(source.resolve()!=target.resolve(),'use a separate file')
    blob=source.read_bytes()
    meta=json.loads(source.with_suffix('.json').read_bytes())
    check(meta['policy_sha256']==digest(blob) and 'compaction'not in meta,'source hash')
    data,info=make(blob)
    meta.update(policy_sha256=digest(data),compaction=info)
    write(target,data,verify)
    write(target.with_suffix('.json'),(json.dumps(meta,indent=2,allow_nan=False)+'\n').encode(),verify)
    print(target,info['sha256'],len(data))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('target',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    build(a.source,a.target,a.verify)
