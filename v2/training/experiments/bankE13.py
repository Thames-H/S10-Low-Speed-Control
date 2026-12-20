"""Build paired PhysX inputs and verify that lateral projection is lossless."""
from pathlib import Path
import hashlib,json,argparse
from s10.control import KEYS,TRACK_START,PIVOT_BEGIN
P=Path('experiments')
def path(t):return P/('stage'+t[:3])/(t+'.json')
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,d,verify):
    if not verify:
        f.parent.mkdir(exist_ok=True)
        with f.open('x')as g:json.dump(d,g,allow_nan=False)
    if read(f)!=d:raise ValueError(f)
    print(f,len(d['options']),sha(f))
def lateral(a):
    parent=read(path('d03y'))
    src=read(path('e13a'))
    names=parent['keys']
    assert names==list(KEYS[:PIVOT_BEGIN]) and src['keys']==list(KEYS)
    q=read(Path('models/sd00af.json'))['parameters']['lateral']
    head=parent['options'][0:3]
    changed=0
    for i,r in enumerate(src['options']):
        u=r['values']
        assert r['axis']==1 and len(u)==len(KEYS)
        assert all(v==q[k] for k,v in zip(KEYS[PIVOT_BEGIN:],u[PIVOT_BEGIN:]))
        new=u[:len(names)]
        raw=new.copy()
        for j,k in enumerate(names):
            if k.startswith(('resume_','rim_relief_','relief_')):
                assert new[j]==q[k]
                raw[j]=parent['options'][2 if i==0 else 23]['values'][j]
        if i==0:
            assert raw==head[2]['values']
            continue
        if i==2:assert raw==read(path('d81b'))['options'][14]['values']
        if i==1:assert raw==parent['options'][23]['values']
        assert all(v==w or k.startswith(('resume_','rim_relief_','relief_'))for k,v,w in zip(names,raw,new))
        meta=dict(name='e13b:'+str(len(head)),original='e13a:'+str(i))
        head.append(dict(axis=1,values=raw,meta=meta))
        changed+=1
    assert changed==len(src['options'])-1
    result=dict(keys=names,options=head,sources={k:sha(path(k))for k in ('d03y','e13a')},code=sha(Path(__file__)))
    write(path('e13b'),result,a.verify)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true')
    lateral(p.parse_args())
