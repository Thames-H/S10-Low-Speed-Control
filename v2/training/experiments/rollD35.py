"""Development-only wheel loading experiments in noisy SDK packets.

For identical settings every perturbation has the same warm-up, uncorrupted
one-frame history, and measurement noise stream. Neither saturation nor
the mechanical model receives a policy-specific correction.
"""
from pathlib import Path
import argparse,copy,hashlib,json,time,ctypes as ct,os
import numpy as np
from . import sensorD31 as stress
from .trialD28 import training_model,NET,KEYS,CONFIG,read,P,digest,save
from .turnPacketB03 import link,sdk,suite,b
from .grip708 import measure
from . import leanC83 as lean

def settings(seed,draws=18):
    return stress.calibration(argparse.Namespace(seed=seed,draws=draws,smoke=False))
def params(tag,axis):
    r=read(Path('models')/(tag+'.json'))['parameters'][('forward','lateral','turn')[axis]]
    return np.array([r[k]for k in KEYS],'f')
def start(rows,net=NET):
    global cache,conditions
    conditions=rows
    cache={}
    link.initialize(net,{})
    stress.original_publish=sdk.publish
class Plant:
    def __init__(self,row):
        self.row=row;self.cfg=c=row['scenario']
        domain=suite.Domain(**c['physics'])
        self.m=training_model(wheel_shape=domain.wheel_shape)
        domain.apply(self.m)
        self.cal=cal=stress.Calibration(row)
        sdk.lib.offline_actor630(None)
        self.handle=sdk.lib.replay_start(os.fsencode(b.POLICY))
        if not self.handle:raise RuntimeError(sdk.lib.replay_error().decode())
        old=sdk.publish,sdk.step
        try:
            sdk.publish=cal.publish
            if cal.shift.any():sdk.step=cal.step
            self.initial=link.WARM(self.m,self.handle,c['hold'],'seated',.5,c['delay'])
        finally:sdk.publish,sdk.step=old
        self.cursor=copy.deepcopy(cal.rng.bit_generator.state)
        self.last=None
        @link.bridge
        def capture(sensor,action):
            self.last=np.ctypeslib.as_array(sensor,shape=(57,))[41:].copy()
            np.ctypeslib.as_array(action,shape=(16,))[:]=self.last
            return 0
        state=self.initial[0]
        sdk.lib.offline_actor630(capture)
        try:sdk.tick(self.handle,sdk.publish(state,np.zeros(3,'f')),True,state.time)
        finally:sdk.lib.offline_actor630(None)
        assert self.last is not None and self.initial[1][0,0]>0.
        self.packets={i:suite.packets(i,c,12)for i in (0,1,2)}
    def close(self):
        if self.handle:
            sdk.lib.replay_close(self.handle);self.handle=None
    def warm(self,*args):
        self.state=copy.copy(self.initial[0])
        return self.state,*self.initial[1:]
    def run(self,values,axis,n,full=False):
        assert n<=600 and axis in (0,1,2)
        raw,sched=(q[:n] for q in self.packets[axis])
        obs=np.empty((n,57),'f');actions=np.empty((n,16),'f')
        feed={'par':values[None]};pos=0;failure=[]
        @link.bridge
        def predict(sensor,action):
            nonlocal pos
            try:
                x=obs[pos]
                x[:]=np.ctypeslib.as_array(sensor,shape=(57,))
                if pos==0:x[41:]=self.last
                feed['obs']=x[None]
                actions[pos]=link.engine.run(None,feed)[0][0]
                np.ctypeslib.as_array(action,shape=(16,))[:]=actions[pos]
                pos+=1;return 0
            except Exception as err:
                failure.append(err);return 1
        before=sdk.warmup,sdk.publish,sdk.step
        sdk.warmup=self.warm
        self.cal.rng.bit_generator.state=copy.deepcopy(self.cursor)
        sdk.publish=self.cal.publish
        if self.cal.shift.any():sdk.step=self.cal.step
        sdk.lib.offline_actor630(predict)
        try:
            warm,_,poses,ctrl,tau,vel=sdk.series(self.m,self.handle,raw,self.cfg['hold'],'seated',.5,
                                                    self.cfg['delay'],sched)
        except Exception:
            if failure:raise failure[0]
            raise
        finally:
            sdk.lib.offline_actor630(None)
            sdk.warmup,sdk.publish,sdk.step=before
        assert pos==(sched[:,1]!=1).sum() and pos>=1
        t=obs[:pos]
        if (np.abs(t[:,6:9]-np.eye(3)[axis]*.05)>1.e-7).any():raise ValueError('not isolated')
        if (t[:,3]**2+t[:,4]**2>.025).any()or (t[:,5]>=-.85).any():
            raise ValueError('outside engagement')
        idx=np.cumsum(sched[:,1]!=1)-1
        h=measure(dict(obs=t[idx],pose=poses,tau=tau,speed=vel,schedule=sched))
        if not full:return h
        row=dict(raw=raw,schedule=sched,warm=warm,pose=poses,speed=vel,square=(tau**2).mean(1),
                     peak=np.abs(tau).max(1),target=ctrl[:,(1,3)])
        return h,row,t[idx],actions[idx],tau

def task(item):
    i,j,axis,k,n,values=item
    if k not in cache:cache[k]=Plant(conditions[k])
    return i,j,cache[k].run(values,axis,n)

def batch(pool,values,axis,cases,n):
    h=np.empty((len(values),len(cases),n,28),'f')
    jobs=((i,j,axis,k,n,x)for j,k in enumerate(cases)for i,x in enumerate(values))
    for i,j,z in pool.imap_unordered(task,jobs,chunksize=2):h[i,j]=z
    assert np.isfinite(h).all()
    return h

def check(a):
    tic=time.monotonic()
    folder=P/'staged31/d31a/sd00af'
    old=read(folder/'plan.json')
    plan=settings(old['seed'])
    assert old['cases']==plan
    start(plan)
    for key in a.cases:
        m=Plant(plan[key])
        for axis in a.axes:
            row=params('sd00af',axis)
            h,data,obs,act,tau=m.run(row,axis,a.ticks,True)
            with np.load(folder/f'{key}-{axis}.npz')as q:
                for k,v in data.items():np.testing.assert_array_equal(v,q[k][:len(v)],err_msg=f'{key} {axis} {k}')
            np.testing.assert_array_equal(h,m.run(row,axis,a.ticks))
            print('exact',key,axis,len(h),round(time.monotonic()-tic,1))
        m.close()
    print('verified',len(a.cases)*len(a.axes),digest(Path(__file__)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=int,nargs='+',default=[0,1,2,6,14,16,18,22])
    p.add_argument('--axes',type=int,nargs='+',default=[1,2])
    p.add_argument('--ticks',type=int,default=600)
    check(p.parse_args())
