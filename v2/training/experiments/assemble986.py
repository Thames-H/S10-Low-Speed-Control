"""Reconstruct a complete controller from independently selected banks.

The lateral profiles supply absolute values. The sequence bank previously
included an older copy of the lateral profile, so only the re-entry and
rolling parameters are applied from it. Include controls for normal
forward travel and turns from the original parent.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from s10.assemble import assemble,read
from s10.control import CONFIG,KEYS

def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()

def build(base,changes):
    q=dict(changes)
    seq,seq_idx=q.pop('sequence')
    slow=q.pop('slow_lateral')
    if not {'recovery','lateral'}<=set(q) or set(q)-{'forward','turn','lateral','recovery'}:
        raise ValueError('unknown or missing controller bank')
    inherited=assemble(base,{})
    result=assemble(base,q)
    reduced=assemble(base,dict(lateral=slow))
    result['slow_lateral']=reduced['parameters']['lateral']
    result['sources']['slow_lateral']=reduced['sources']['lateral']
    entries,stamp=read(seq)
    if not 0<=int(seq_idx)<len(entries):raise ValueError('sequence index')
    row=entries[int(seq_idx)]
    lanes=dict(x='forward',y='lateral',yaw='turn',slow='slow_lateral')
    if set(row)-set(lanes):raise ValueError('unrecognized sequence')
    for code,axis in lanes.items():
        selected=result['slow_lateral'] if code=='slow' else result['parameters'][axis]
        if set(selected)!=set(KEYS):raise ValueError('missing parameter')
        for key,value in row.get(code,{}).items():
            if key not in CONFIG:raise ValueError(key)
            if not key.startswith(('resume_','relief_','rim_relief_')):continue
            selected[key]=float(np.float32(value))
        # Search ranges constrain new values only. Some frozen roll
        # gains predate the tighter bounds used to train lateral motion.
        prior=inherited['parameters']['lateral' if code=='slow' else axis]
        for key,value in selected.items():
            if value==prior[key]:continue
            bounds=np.asarray(CONFIG[key][:2],dtype='f')
            if not np.isfinite(value)or not bounds[0]<=np.float32(value)<=bounds[1]:
                raise ValueError((axis,key,value))
    result['sources']['sequence']=dict(stamp,index=int(seq_idx),code=digest(Path(__file__)))
    return result

def serialize(record):
    return (json.dumps(record,indent=1,allow_nan=False)+'\n').encode()

def write(record,path,verify=False):
    data=serialize(record)
    if verify:
        if data!=path.read_bytes():raise ValueError('nonidentical parameter file')
    else:
        with path.open('xb')as f:f.write(data)
    print('assembled',path,digest(path))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('experiments/s554b.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    fields=('lateral','recovery','slow_lateral','sequence','forward','turn')
    for key in fields:
        p.add_argument('--'+key,nargs=2,metavar=('BANK','INDEX'),required=key not in fields[-2:])
    a=p.parse_args()
    refs={k:(Path(getattr(a,k)[0]),int(getattr(a,k)[1]))for k in fields if getattr(a,k)}
    write(build(a.base,refs),a.output,a.verify)
