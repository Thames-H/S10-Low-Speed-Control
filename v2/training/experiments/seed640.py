"""Restart exact SDK learning rollouts without repeating the 9.5 s warmup.

Only for constant, pure y demand after the policy has reached full PD
gains. Capture the original last ONNX action directly, retain the true
motor packet used during the delay, and restore all MuJoCo solver state.
Each replay resets the policy's one-frame history at the first callback.
This module has no hardware or transport API.
"""
from pathlib import Path
import argparse,copy,ctypes as ct,os,time
import numpy as np
import baseline as b
from . import sdk630 as link
from .single606 import graph
from .lateral411 import P,read,save,sha
from .eval414 import matrix
from s10 import sdk_replay as sdk

class Restart:
    def __init__(self,delay):
        self.m=b.load_model()
        self.delay=delay
        sdk.lib.offline_actor630(None)
        self.handle=sdk.lib.replay_start(os.fsencode(b.POLICY))
        if not self.handle:raise RuntimeError(sdk.lib.replay_error().decode())
        self.initial=link.WARM(self.m,self.handle,5,'seated',.5,delay)
        self.last=None
        @link.bridge
        def capture(sensor,action):
            self.last=np.ctypeslib.as_array(sensor,shape=(57,))[41:].copy()
            np.ctypeslib.as_array(action,shape=(16,))[:]=self.last
            return 0
        state=self.initial[0]
        sdk.lib.offline_actor630(capture)
        sdk.tick(self.handle,sdk.publish(state,np.zeros(3,'f')),True,state.time)
        sdk.lib.offline_actor630(None)
        assert self.last is not None and self.initial[1][0,0]>0.
    def close(self):
        if self.handle:
            sdk.lib.replay_close(self.handle)
            self.handle=None
    def warm(self,*args):
        self.state=copy.copy(self.initial[0])
        return (self.state,*self.initial[1:])
    def run(self,par,n,target=.05,details=False):
        feed={'par':np.asarray(par,dtype='f')[None]}
        expected=np.array([0.,target,0.],'f')
        obs=np.empty((n,57),'f')
        index=0
        failed=[]
        @link.bridge
        def predict(sensor,action):
            nonlocal index
            try:
                x=obs[index];x[:]=np.ctypeslib.as_array(sensor,shape=(57,))
                if index==0:x[41:]=self.last
                feed['obs']=x[None]
                np.ctypeslib.as_array(action,shape=(16,))[:]=link.engine.run(None,feed)[0][0]
                index+=1
                return 0
            except Exception as err:
                failed.append(err)
                return 1
        sdk.warmup=self.warm
        sdk.lib.offline_actor630(predict)
        inputs=np.broadcast_to(np.array([0.,2.*target,0.],'f'),(n,3))
        try:
            _,_,p,u,t,v=sdk.series(self.m,self.handle,inputs,5,'seated',.5,self.delay)
        except Exception:
            if failed:raise failed[0]
            raise
        finally:
            sdk.lib.offline_actor630(None)
            sdk.warmup=link.WARM
        if index!=n or (obs[:,6:9]!=expected).any():raise ValueError('command transformed')
        if (obs[:,3]**2+obs[:,4]**2>.025).any()or (obs[:,5]>=-.85).any():
            raise ValueError('outside engagement')
        if details:return dict(obs=obs,poses=p,commands=u,torque=t)
        h=np.zeros((n,28),'f')
        r=np.unwrap(p[:,3])
        move=np.diff(p[:,0]+1j*p[:,1])*50*np.exp(-.5j*(r[1:]+r[:-1]))
        h[:,:4]=np.stack([move.real,move.imag,np.diff(r)*50,p[1:,2]],1)
        h[:-1,4:6]=obs[1:,[4,3]]*np.array([-1.,1.])
        h[:-1,6:9]=obs[1:,:3]*4.
        h[-1,4:6]=h[-2,4:6]
        h[-1,6:9]=self.state.sensordata[7:10]
        h[:,9]=np.sqrt(np.mean(np.diff(v.astype(float),axis=0)[:,np.arange(16)%4!=3]**2,1))
        h[:,10]=np.max(abs(t),axis=(1,2))
        h[:,12:28]=np.mean(t**2,axis=1)
        if not np.isfinite(h).all():raise ValueError('non-finite rollout')
        return h

def check(a):
    tic=time.monotonic()
    target=.025 if a.slow else .05
    net=graph() if a.native=='ort'else P/('stage635'if a.slow else 'stage610')/a.native
    link.initialize(net,{})
    if a.slow:
        table=[('621d',76,'C'),('625a',111,'D')]
        root=P/'stage636'/'636a'
    else:
        table=[('621d',76,'s621bf'),('625a',166,'s625af')]
        root=P/'stage630'/'630b'
    verified=[]
    for delay in [0,4,8]:
        sim=Restart(delay)
        try:
            for k,j,tag in [*table,table[0]]:
                row=matrix(read(P/('stage'+k[:3])/(k+'.json')))[j]
                truth=root/(tag+'-'+str(delay)+'.npz')
                actual=sim.run(row,a.steps,target,True)
                with np.load(truth)as z:
                    for key,h in actual.items():np.testing.assert_array_equal(h,z[key][:len(h)],err_msg=key)
                verified.append(dict(record=sha(truth),tag=tag,steps=a.steps,delay=delay))
                print('identical',tag,delay,a.steps,round(time.monotonic()-tic,2),flush=True)
        finally:sim.close()
    save(P/'stage640'/(a.name+'.json'),dict(tests=verified,source=sha(Path(__file__)),
           sdk=sha(link.RUNNER),bridge=sha(Path(link.__file__)),native=a.native))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--slow',action='store_true')
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--native',default='ort')
    check(p.parse_args())
