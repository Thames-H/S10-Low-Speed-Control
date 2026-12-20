"""Development-only replay of captured cost schedules for the yaw model.

Reuse the same warm-up and SDK internals as turnPacketB03. Verify identity
at every physics step on the archived actuator and pose sequences before
comparing values for other parameters. No calls to a robot or external API.
"""
from pathlib import Path
import argparse,ctypes as ct, csv, json,time,multiprocessing as mp
import numpy as np
from . import deadlineA81 as clock
from .turnPacketB03 import TurnPackets, P, ENG, link, suite, calibrated, KEYS, read, sha, save, sdk
from .grip708 import measure
import torch

ROOT=P/'stageb83'
FOLDER=P/'stagea81/b75clock'
SUB='physical_yaw-08-03-native'
AXIS='physical_yaw'

def schedule(entries,delay):
    wall=np.full(len(entries),-1,dtype=np.int64)
    next_tick=0
    for i,t in enumerate(entries):
        if i<next_tick:continue
        wall[i]=int(t)
        next_tick=i+max(1,(clock.sample(t,delay)+19)//20)
    return wall

def plans(synthetic=True):
    source=list(csv.DictReader((FOLDER/'results.csv').open()))
    result={}
    for r in source:
        if r['backend']!='native' or r['axis']!=AXIS:continue
        key=r['case'];f=FOLDER/'records'/(key+'.npz')
        if sha(f)!=r['sha256']:raise ValueError(f)
        with np.load(f)as z:w=z['elapsed']
        assert w.shape==(600,)
        result[key]=dict(extra=int(r['extra_ms']),wall=w.tolist(),record=str(f),sha256=sha(f))
    assert len(result)==15
    if synthetic:
        for d in (0,4,6,8,9,10,11,12,13,14,15,16,18):
            result['fixed_'+str(d)]=dict(extra=d,wall=[0]*600)
        r=result[SUB]
        obs=np.asarray(r['wall'])
        valid=obs>=0
        # These two counterfactuals are artificial disturbances. Retain the
        # recorded gap pattern in one, eliminate skipped ticks in the other.
        padded=obs.copy()
        padded[~valid]=int(np.median(obs[valid]))
        for d in [0,4]:
            result['cost_plus_'+str(d)]=dict(extra=d,wall=schedule(padded,d).tolist())
        result['capped_no_gap']=dict(extra=8,wall=np.minimum(padded,12000000).tolist())
        for key,idx in [('start',np.arange(600)<100),('late',np.arange(600)>=100)]:
            vals=np.where(idx,padded,3000000)
            result['vary_'+key]=dict(extra=8,wall=schedule(vals,8).tolist())
    return result

class Timed:
    def __init__(self,n=600):
        self.model=TurnPackets(suite.scenarios(0,899071)['fixed4'],.05,n)
    def run(self,settings,p,keep=False):
        wall=np.asarray(settings['wall'],dtype=np.int64)
        obs=np.empty((len(wall),57),'f')
        pos=0;failed=[]
        feed={'par':np.asarray(p,'f')[None]}
        @link.bridge
        def predict(sensor,action):
            nonlocal pos
            try:
                x=obs[pos];x[:]=np.ctypeslib.as_array(sensor,shape=(57,))
                if not pos:x[41:]=self.model.last
                feed['obs']=x[None]
                y=link.engine.run(None,feed)[0][0]
                np.ctypeslib.as_array(action,shape=(16,))[:]=y
                pos+=1
                return 0
            except Exception as err:
                failed.append(err)
                return 1
        clock.model=self.model.m
        sdk.warmup=self.model.warm
        sdk.lib.offline_actor630(predict)
        try:
            raw=clock.episode(self.model.handle,AXIS,settings['extra'],len(wall),wall=wall)
        except Exception:
            if failed:raise failed[0]
            raise
        finally:
            sdk.lib.offline_actor630(None)
            sdk.warmup=link.WARM
        if pos!=int((wall>=0).sum()):raise ValueError('wrong call count')
        np.testing.assert_array_equal(raw['elapsed'],wall)
        calls=np.cumsum(raw['calls'])-1
        views=obs[calls]
        if np.any(views[:,5]>-.85)or np.any(views[:,3]**2+views[:,4]**2>.025):raise ValueError('outside yaw scope')
        h=measure(dict(pose=raw['poses'],speed=raw['speeds'],obs=views,tau=raw['torque']))
        if keep:return h,raw
        return h

def init(design,vectors):
    global runner,scenarios,policies
    scenarios=design;policies=vectors
    link.initialize(ENG/'b03a',{})
    runner=Timed()

def one(job):
    i,key=job
    opts=scenarios[key]
    signal,d=runner.run(opts,policies[i],True)
    checked=0
    if i==1 and 'record'in opts:
        with np.load(opts['record'])as f:ref=dict(f)
        clock.compare(ref,d)
        checked=1
    z=clock.report(key,AXIS,opts['extra'],0,'native',d)
    z.update(row=i,checked=checked,leg_delta=float(np.sqrt(np.mean(signal[:,9].astype(float)**2))),
          gyro=float(np.sqrt(np.mean(np.sum(signal[:,6:8].astype(float)**2,axis=1)))))
    return z

def main(a):
    torch.set_num_threads(1)
    tic=time.monotonic()
    src=P/'stageb82'/(a.bank+'.json')
    spec=read(src)
    assert spec['keys']==list(KEYS)
    rows=np.array([r['values'] for r in spec['options']],'f')
    base=read(P/'stageb63/b63b.json')['options']
    np.testing.assert_array_equal(rows[1],np.array(base[38]['values'],'f'))
    dest=ROOT/a.name;dest.mkdir(parents=True,exist_ok=False)
    design=plans()
    perm=list(dict.fromkeys([1,*a.rows]))
    save(dest/'plan.json',dict(plan=design,source=sha(src),engine=calibrated(),
        file=sha(Path(__file__)),scheduler=sha(Path(clock.__file__)),settings=vars(a)))
    jobs=[(i,k)for i in perm for k in [SUB,*[t for t in design if t!=SUB]]]
    data=[]
    with (dest/'results.csv').open('x',newline='')as f, mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(design,rows))as pool:
        for n,v in enumerate(pool.imap(one,jobs)):
            if not n:
                w=csv.DictWriter(f,fieldnames=list(v),lineterminator='\n')
                w.writeheader()
            w.writerow(v);f.flush()
            data.append(v)
            if n==0 or v['case']==SUB or (n+1)%len(design)==0:
                print(n+1,len(jobs),v['row'],v['case'],round(v['achieved'],6),round(v['min_1s'],6),round(time.monotonic()-tic,1),flush=True)
    if sum(z['checked']for z in data)!=15: raise ValueError('unmatched inputs')
    print('checked 15 records and',len(data),'simulations',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--bank',default='b82a')
    p.add_argument('--rows',type=int,nargs='+',default=[0,1])
    p.add_argument('--workers',type=int,default=3)
    main(p.parse_args())
