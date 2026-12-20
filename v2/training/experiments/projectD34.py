"""Compose the guarded forward trim and a yaw profile, allowing the tested right-rear limiter on yaw.

The historical actuator, phase and body feedback coefficients precede the
two extensions. Pure yaw profiles may opt into the rear hip limiter, while all
other lateral-only gains remain at their original values. Record both policies' full provenance.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from s10.control import KEYS,CONFIG,param_table,PIVOT_BEGIN,TRACK_START
from s10.search import load_params
from .assemble986 import build,write

def make_bank(inputbank,outputbank,base,index,verify):
    doc=json.loads(inputbank.read_bytes())
    common=list(KEYS[:TRACK_START]);yaw=list(KEYS[PIVOT_BEGIN:])
    if doc['keys'] not in [common+yaw,list(KEYS)]or len(set(KEYS))!=len(KEYS):raise ValueError('yaw layout')
    reference=load_params(base)[2].numpy()
    assert reference.shape==(len(KEYS),)
    assert list(KEYS[TRACK_START:PIVOT_BEGIN]) and all(
        name.startswith(('tempo_','burst_','rear_clip_','payload_'))for name in KEYS[TRACK_START:PIVOT_BEGIN])
    for k in ['tempo_gain','rear_clip_gain','payload_enable']:
        if k in KEYS:assert reference[KEYS.index(k)]==0
    assert len(doc['options'])>index>=0
    inp=doc['options'][index]
    assert inp['axis']==2 and len(inp['values'])==len(doc['keys'])
    col=[KEYS.index(k)for k in doc['keys']]
    choice=reference.copy()
    v=np.array(inp['values'],'f')
    assert np.isfinite(v).all()
    choice[col]=v
    protected=[i for i in range(TRACK_START,PIVOT_BEGIN)if not KEYS[i].startswith('rear_clip_')]
    np.testing.assert_array_equal(choice[protected],reference[protected])
    for k in KEYS[TRACK_START:PIVOT_BEGIN]:
        if not k.startswith('rear_clip_'):continue
        l,h=CONFIG[k][:2]
        if not l<=float(choice[KEYS.index(k)])<=h:raise ValueError(k)
    np.testing.assert_array_equal(choice[col],v)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    row=dict(axis=2,values=choice.tolist(),meta=dict(yaw=inp.get('meta',{}),row=index,
        yaw_file=inputbank.name,yaw_sha256=sha(inputbank),base_sha256=sha(base),
        controller=sha(Path('s10/control.py')),composition=sha(Path(__file__))))
    pack=dict(keys=list(KEYS),options=[row])
    if not verify:
        with outputbank.open('x')as f:json.dump(pack,f,allow_nan=False)
    assert json.loads(outputbank.read_bytes())==pack
    return outputbank,0

def generate(a):
    path=a.output.with_name(a.output.stem+'-turn.json')
    turned=make_bank(Path(a.turn[0]),path,a.base,int(a.turn[1]),a.verify)
    banks={k:(Path(getattr(a,k)[0]),int(getattr(a,k)[1]))for k in
           ('forward','lateral','slow_lateral','recovery','sequence')}
    model=build(a.base,dict(banks,turn=turned))
    from s10.transition import FORWARD_REFERENCE
    old=json.loads(a.reference.read_bytes())
    previous=old['parameters']['forward']
    assert all(previous[k]==v for k,v in FORWARD_REFERENCE.items())
    now=model['parameters']['forward']
    assert set(now)==set(previous)==set(KEYS)
    delta={k for k in previous if previous[k]!=now[k]}
    assert delta<=set(FORWARD_REFERENCE),delta-set(FORWARD_REFERENCE)
    bank=json.loads(banks['forward'][0].read_bytes())
    assert bank['keys']==list(KEYS)
    np.testing.assert_array_equal(np.asarray([now[k]for k in KEYS],'f'),
        np.asarray(bank['options'][banks['forward'][1]]['values'],'f'))
    model['sources']['reference']=dict(file=a.reference.name,sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest())
    write(model,a.output,a.verify)
    print('checked forward changes',sorted(delta))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('experiments/s554b.json'))
    p.add_argument('--reference',type=Path,default=Path('models/sd00af.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    for k in ('forward','lateral','slow_lateral','turn','recovery','sequence'):
        p.add_argument('--'+k,nargs=2,required=True)
    generate(p.parse_args())
