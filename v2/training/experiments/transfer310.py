"""Paired motor and gait differences during the fast segment after a slow command.

This is a descriptive simulation comparison. The two policies receive
the same commands, timings and terrain for a trial. Keep the success
table for all trials. For gait, show both the common passes and all
upright pairs. Group nearby step/beam/stair trials into a block before
estimating variation and keep the two paired observations together.
"""
import argparse,csv,hashlib,io,json
from pathlib import Path
import numpy as np

E=Path('experiments')
JOINTS=[leg+'_'+key+'_joint'for leg in ('fl','fr','hl','hr')for key in ('hipx','hipy','knee','wheel')]
METRICS=['gyro_rms','leg_delta_rms','torque_rms','torque_peak','total_abs_power_W']
KEYS=METRICS+JOINTS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,raw,verify):
    if p.exists()or verify:
        assert p.read_bytes()==raw,p
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb')as f:f.write(raw)

def csvfile(path,rows,verify):
    f=io.StringIO()
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    write(path,f.getvalue().encode(),verify)

def base(tag,group):
    return E/('stage'+tag[1:4])/(tag+'-'+group)/'summary.json'

def collect(tag,grid,reference,groups):
    files={};summary={};cases={}
    def record(p):
        files[str(p)]=sha(p)
        return files[str(p)]
    def read(p):
        record(p)
        return json.loads(p.read_bytes())
    stock=record(Path('sources/policy.onnx'))
    names=[tag]+([reference]if reference else [])
    models={k:record(Path('models')/(k+'.onnx'))for k in names}
    for group in groups:
        official=[];candidate=[];trials=[];count=0
        def add(k,v,r,c):
            nonlocal count
            assert r['command_sha256']==c['command_sha256']
            assert len(c['state_sha256'])==len(c['action_sha256'])==64
            count+=1
            if v['spec']['terrain']=='flat':
                assert r['clear']is c['clear']is None
                return
            official.append(r);candidate.append(c)
            if group!='terrain':
                first,fast=v['spec']['commands']
                assert first[0]==v['spec']['leadin'] and fast[0]==7. and fast[1]>.42 and not any(fast[2:])
                axis=('x','y','yaw')[list(first[1:]).index(.05)]
                assert k.endswith('_'+axis)and sum(abs(t)for t in first[1:])==.05
                assert c['phases']['forward']['steps']==r['phases']['forward']['steps']==350
                # Each nominal/perturbed block bundles all three terrains
                # and axes. Near-boundary blocks contain one stair trial.
                prefix='_'.join(k.split('_')[:2])
                trials.append((k,prefix,axis,r,c))
        if group in ('terrain','approach'):
            records={k:read(base(k,group))for k in names}
            for name,doc in records.items():
                assert doc['meta']['official_sha256']==stock
                assert doc['meta']['candidate_sha256']==models[name]
                assert doc['trials']==records[tag]['trials'],(group,name,tag)
            for key,row in records[tag]['trials'].items():
                add(key,row,row['official'],row['candidate'])
            assert count==dict(terrain=254,approach=432)[group]
        else:
            plan=grid/'plan.json';p=read(plan)
            assert all(p['models'][k]['sha256']==v for k,v in dict(official=stock,**models).items())
            spec=p['suites'][group]
            d=read(grid/(group+'.json'))
            assert d['meta']['plan_sha256']==sha(plan)and d['meta']['group']==group
            for k,v in d['trials'].items():
                if reference:assert v[tag]==v[reference],(group,k,reference,tag)
                add(k,v,v['official'],v[tag])
            assert count==(spec['n']if group=='near'else 9*spec['blocks'])
        pairs=list(zip(official,candidate))
        hist=dict(trials=len(pairs),official=sum(x['clear']for x,y in pairs),
              candidate=sum(y['clear']for x,y in pairs),
              both=sum(x['clear']and y['clear']for x,y in pairs),
              lost=sum(x['clear']and not y['clear']for x,y in pairs),
              gains=sum(y['clear']and not x['clear']for x,y in pairs),
              falls=sum(not y['upright']for x,y in pairs),other_comparisons=count-len(pairs))
        assert hist['both']+hist['gains']==hist['candidate']
        assert hist['both']+hist['lost']==hist['official']
        summary[group]=hist
        if trials:cases[group]=trials
    return dict(tag=tag,identical_reference=reference,checksums=files,counts=summary),cases

def blocks(trials,phase):
    def metrics(row):
        t=row['phases'][phase]
        return [t[k]for k in METRICS]+t['per_joint_rms']
    groups=sorted(set(q[1]for q in trials));idx={k:j for j,k in enumerate(groups)}
    x=np.asarray([[metrics(r),metrics(c)]for _,_,_,r,c in trials],dtype=float)
    assert x.shape==(len(trials),2,len(KEYS))and np.isfinite(x).all()
    totals=np.zeros((len(groups),2,len(KEYS)))
    for row,entry in zip(x,trials):totals[idx[entry[1]]]+=row
    return x,totals

def compare(info,cases):
    # Relative change is a ratio of paired arithmetic means. In each
    # draw all samples of the chosen block share its multiplicity.
    rows=[]
    for group,trials in cases.items():
        for condition in ('clear','upright'):
            good=[q for q in trials if q[3][condition]and q[4][condition]]
            for axis in ('all','x','y','yaw'):
                subset=[q for q in good if axis=='all'or q[2]==axis]
                if not subset:continue
                for phase in ('first','forward'):
                    x,totals=blocks(subset,phase)
                    n=len(totals);a,c=x.mean(0)
                    delta=x[:,1]-x[:,0]
                    assert (a>0.).all()
                    rng=np.random.default_rng(info['seed'])
                    weight=rng.multinomial(n,np.full(n,1./n),size=info['draws'])
                    sample=weight.astype(float)@totals.reshape(n,-1)
                    s,t=np.split(sample,2,1)
                    assert (s>0.).all()
                    lo,hi=np.quantile(100.*(t/s-1.),[.025,.975],axis=0)
                    at=np.argmax(delta,axis=0)
                    for i,k in enumerate(KEYS):
                        row=dict(group=group,pairs=condition,axis=axis,phase=phase,
                              count=len(x),blocks=n,measurement=k,official=a[i],candidate=c[i],
                              delta=c[i]-a[i],change_pct=100.*(c[i]/a[i]-1.),
                              interval_low=lo[i],interval_high=hi[i],
                              above=int(np.sum(delta[:,i]>0.)),maximum_delta=delta[at[i],i],
                              worst_trial=subset[at[i]][0])
                        rows.append({k:f'{v:.10g}'if isinstance(v,(float,np.floating))else v for k,v in row.items()})
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True)
    p.add_argument('--identical')
    p.add_argument('--grid',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    groups=['terrain','approach']+(['near','broad']if a.grid else [])
    info,trials=collect(a.tag,a.grid,a.identical,groups)
    info.update(seed=369271,draws=2048,script=sha(Path(__file__)))
    target=a.out/'paired.csv'
    data=compare(info,trials)
    csvfile(target,data,a.verify)
    info.update(output=sha(target),rows=len(data))
    write(a.out/'summary.json',(json.dumps(info,sort_keys=True,indent=2)+'\n').encode(),a.verify)
    for k,v in info['counts'].items():print(k,v)
    print('Verified'if a.verify else 'Stored',len(data),'records',info['output'])

if __name__=='__main__':main()
