"""Reconstruct lateral rows for export with strict float32 endpoint checks.

An older float32 interpolation rounded two unchanged endpoint parameters
outwards by one representable step. Leave the source banks immutable.
Restore only these endpoints and replay every selected row after repair.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from s10.control import KEYS, CONFIG
P=Path('experiments')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def path(tag):return P/('stage'+tag[:3])/(tag+'.json')
def blend(a,b,t):
    x=a.astype('d');y=b.astype('d')
    v=(x+(y-x)*float(t)).astype('f')
    np.testing.assert_array_equal(v[a==b],a[a==b])
    return v
def bound(v,base):
    if not np.isfinite(v).all():raise ValueError('nonfinite')
    lo,hi=np.array([CONFIG[k][:2]for k in KEYS],dtype='f').T
    out=v.copy();meta={}
    for j in np.flatnonzero(((v<lo)|(v>hi))&(v!=base)):
        name=KEYS[j]
        if name not in {'trim_load','begin_roll_06'}:raise ValueError((name,v[j]))
        edge=lo[j] if v[j]<lo[j] else hi[j]
        if np.nextafter(edge,v[j])!=v[j] or edge!=base[j]:raise ValueError((name,edge,base[j]))
        out[j]=edge
        meta[name]=dict(before=float(v[j]),after=float(edge))
    if ((out!=base)&((out<lo)|(out>hi))).any():raise ValueError('bounds')
    return out,meta
def main(a):
    base=read(path('b66a'));reference=np.array(base['options'][12]['values'],'f')
    rows=[];parents={'b66a':sha(path('b66a'))};sources={}
    def add(t,i):
        if t not in sources:
            d=read(path(t));assert d['keys']==list(KEYS) and d['options'][2]['values']==reference.tolist()
            sources[t]=d['options'];parents[t]=sha(path(t))
        original=sources[t][i]
        assert original['axis']==1
        v=np.asarray(original['values'],'f')
        q,fix=bound(v,reference)
        rows.append(dict(axis=1,values=q.tolist(),meta=dict(name=t+'-'+str(i),parent=t,index=i,repair=fix)))
    for i in [0,1,2,3,4,7,9,11,30,13,15]:add('c54y',i)
    for i in [7,8,9,10,11,12,13,14,15,16,19,20,21,23,24,25,27,28,29,30,31,32]:add('c63y',i)
    assert len({np.array(x['values'],'f').tobytes()for x in rows})==len(rows)
    pack=dict(options=rows,keys=list(KEYS),parents=parents,code=sha(Path(__file__)),control=sha(Path("s10/control.py")))
    f=path(a.tag);f.parent.mkdir(exist_ok=True)
    if a.verify:
        if read(f)!=pack:raise ValueError('changed output')
    else:
        with f.open('x')as g:json.dump(pack,g,allow_nan=False)
    print(a.tag,len(rows),sum(len(x['meta']['repair'])for x in rows),sha(f))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('tag')
    p.add_argument('--verify',action='store_true');main(p.parse_args())
