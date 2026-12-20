"""Measure closed-loop SDK movement after tire compensation.

Use full replays starting at rest. Compare candidates with one calibrated
bank, recording every tick and all 16 motors for development analysis.
"""
from pathlib import Path
import numpy as np
import torch,argparse,time,multiprocessing as mp
from .grip708 import measure
from .seed640 import link,read,save,P,sha
from .eval414 import matrix
from .timed705 import suite,Packets

def engine_for(a):
    where=P/'stagea44'
    src=where/a.native
    v=read(src/(a.verified+'.json'))
    assert v['source']==sha(where/'dev.onnx')and v['runner']==sha(Path('build/native613.so'))
    assert v['compiled']==sha(src/'model.so')and v['inputs']==sha(src/'spec.json')
    assert sum(t[2]for t in v['tests']if t[0].endswith(':'+str(a.command)) or ':' not in t[0])>=9000
    p=read(src/(a.audit+'.json'))
    assert p['engine']==v['compiled'] and p['runner']==sha(link.RUNNER)
    assert p['source']==sha(P/'timed705.py')
    assert sum(q['steps']for q in p['tests'] if q['target']==a.command)>=3750
    return src

def initialize(net,db,u,t):
    global target,table,ticks
    link.initialize(net,{})
    target=u;table=db;ticks=t

def task(x):
    seed,name,case,folder=x
    test=Packets(case,target,ticks)
    ret=[]
    try:
        for label,params in table.items():
            data=test.run(params)
            h=measure(data)
            p=data['pose']
            if label==next(iter(table)):
                ref=data
            angle=np.unwrap(p[:,3])-p[0,3]
            pos=p[:,0]+1j*p[:,1]
            dx=((pos-pos[0])*np.exp(-1j*p[0,3])).real
            v=h[:,1]
            def minimum(k):
                a=np.r_[0.,v.astype('d').cumsum(0)]
                return float(((a[k:]-a[:-k])/k).min())
            after=h[135:]
            def rms(z):return float(np.sqrt((z.astype(float)**2).mean(0).sum()))
            changed=(data['act']!=ref['act']).any(1)
            r=dict(name=name,label=label,seed=seed,changes=int(changed.sum()),
                   first=int(np.argmax(changed)) if changed.any() else -1,
                   shape=case['physics']['wheel_shape'],timing=case['timing'],
                   y=float(v.mean()),lowest=float(v.min()),back=int((v<0).sum()),
                   dist=float(-np.minimum(v,0.).sum()*.02),weak=minimum(10),one=minimum(50),
                   dx=float(abs(dx).max()),yaw=float(np.rad2deg(abs(angle).max())),
                   gy=rms(after[:,6:8]),wx=rms(after[:,2]),dv=rms(after[:,9]),
                   steadyback=int((after[:,1]<0).sum()),sd=float(after[:,1].std()),
                   vx=rms(after[:,0]),rms=float(np.sqrt(h[:,12:].mean())),
                   motors=np.sqrt(h[:,12:].mean(0)).tolist(),
                   peak=float(h[:,10].max()),hot=np.sqrt(h[:250,12:].mean(0)).tolist(),
                   gpeak=float(np.hypot(h[:,6],h[:,7]).max()),late=float(after[:,1].mean()))
            if not np.isfinite(h).all():raise ValueError((seed,name,label))
            if folder:
                np.savez_compressed(folder/f'{seed}-{name}-{label}.npz',
                        h=h,poses=p,targets=data['cmd'],schedule=test.schedule)
            ret.append(r)
    finally:test.close()
    return ret

def main(a):
    tic=time.monotonic()
    torch.set_num_threads(1)
    net=engine_for(a)
    if not 145<=a.ticks<=750:raise ValueError('support')
    data={};sources={}
    for token in a.select:
        k,i=token.split(':')
        src=P/('stage'+k[:3])/(k+'.json')
        sources[k]=sha(src)
        data[token]=matrix(read(src))[int(i)]
    folder=P/'stage709'/a.name
    folder.mkdir(parents=True,exist_ok=False)
    pending=[]
    for seed in a.seeds:
        for name,case in suite.scenarios(a.count,seed).items():
            if a.scenes and name not in a.scenes:continue
            if seed!=a.seeds[0] and not name.startswith('mix'):continue
            if a.shape and a.shape!=case['physics']['wheel_shape']:continue
            pending.append((seed,name,case,folder if a.trace else None))
    if not pending:raise ValueError('no cases')
    save(folder/'plan.json',dict(params=vars(a),code=sha(Path(__file__)),banks=sources,
            engine=sha(net/'model.so'),cases=len(pending)))
    rows=[]
    with mp.get_context('fork').Pool(a.workers,initializer=initialize,
            initargs=(net,data,a.command,a.ticks))as pool:
        for j,items in enumerate(pool.imap_unordered(task,pending)):
            rows.extend(items)
            print(j+1,items[0]['name'],[x['changes'] for x in items],
                  [x['back'] for x in items],round(time.monotonic()-tic,1),flush=True)
    save(folder/'results.json',sorted(rows,key=lambda x:(x['seed'],x['name'],x['label'])))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='a44a');p.add_argument('--verified',required=True)
    p.add_argument('--audit',default='a44g')
    p.add_argument('--select',nargs='+',required=True)
    p.add_argument('--command',type=float,required=True,choices=[.025,.05])
    p.add_argument('--workers',type=int,default=4);p.add_argument('--ticks',type=int,default=750)
    p.add_argument('--count',type=int,default=30);p.add_argument('--seeds',nargs='+',type=int,default=[899071])
    p.add_argument('--scenes',nargs='+');p.add_argument('--shape',choices=['capsule','cylinder'])
    p.add_argument('--trace',action='store_true')
    main(p.parse_args())
