"""Build a fixed, traceable three-axis controller from screened candidates.

Example
    python -m s10.assemble --base models/s10_low_speed.json \
      --lateral work/bank.json 2 --turn work/bank.json 7 --out work/seed.json
The output is a parameter file for s10.export or further offline training.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from .control import KEYS
from .search import AXES, load_params


def read(path):
    raw=Path(path).read_bytes()
    return json.loads(raw),dict(file=Path(path).name,sha256=sha256(raw).hexdigest())


def assemble(base,updates):
    seed,source=read(base)
    params=load_params(base).numpy()
    output=dict(profile=seed['profile'],holding=seed['holding'],sources={'base':source})
    if 'transition' in seed:output['transition']=bool(seed['transition'])
    if 'recovery' in seed:output['recovery']=seed['recovery']
    for name,(filename,index) in updates.items():
        doc,ref=read(filename)
        i=int(index)
        if not 0<=i<len(doc['options']):raise ValueError('no option '+str(index))
        opt=doc['options'][i]
        if name=='recovery':
            if 'axis' in opt or output['profile']!='smooth':
                raise ValueError('recovery needs a transition bank and smooth profile')
            from .handover import Recovery
            Recovery(opt)
            output['recovery']=opt
        else:
            a=AXES.index(name)
            if opt['axis']!=a:raise ValueError('axis mismatch for '+name)
            if 'keys' not in doc:raise ValueError('use a bank with named parameter columns')
            keys=doc['keys']
            values=np.asarray(opt['values'],np.float32)
            if (values.ndim!=1 or len(values)==0 or len(values)>len(keys) or
                list(KEYS[:len(keys)])!=keys or not np.isfinite(values).all()):
                raise ValueError('incompatible parameter columns in '+name)
            params[a,:len(values)]=values
        output['sources'][name]=dict(ref,index=i)
    if not np.isfinite(params).all():raise ValueError('non-finite parameters')
    output['parameters']={k:dict(zip(KEYS,row.tolist())) for k,row in zip(AXES,params)}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',required=True,type=Path)
    fields=(*AXES,'recovery')
    for name in fields:parser.add_argument('--'+name,nargs=2,metavar=('BANK','INDEX'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    updates={k:getattr(args,k) for k in fields if getattr(args,k) is not None}
    payload=assemble(args.base,updates)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(payload,stream,indent=1,allow_nan=False)
        stream.write('\n')
    print('Saved',args.out,payload['sources'])


if __name__=='__main__':main()
