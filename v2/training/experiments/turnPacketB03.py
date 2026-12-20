"""Replay constant commands with delayed, stale and missed SDK packets.

Training only. A simulator warmup and action history are retained across
iterations. The harness compares the time-aligned arrays with real ONNX
SDK recordings before any fit. The test cases are development samples.
"""
from pathlib import Path
import os,argparse,time,ctypes as ct,copy
import numpy as np
import torch
import baseline as b
from .seed640 import link,sdk,sha,read,P,save
from . import seat270 as suite
from s10.control import CONFIG,KEYS

class TurnPackets:
    def __init__(self,case,target,n,cut=0):
        dom=suite.Domain(**case['physics'])
        self.m=b.load_model(wheel_shape=dom.wheel_shape)
        dom.apply(self.m)
        self.case=case;self.target=target;self.total=n
        if target!=.05 or n>750 or n<1:raise ValueError('yaw profile')
        inputs,schedule=suite.packets(2,case,15)
        # SDK replay divides in float32. The C++ header multiplies
        # the incoming float by double 0.6 before rounding to float.
        # Rounding a double quotient first changes the command by 1 ULP.
        self.physical=np.float32(float(inputs[0,2])*.6)
        self.raw=inputs[:n];self.schedule=schedule[:n]
        self.offset=0;self.first=None
        sdk.lib.offline_actor630(None)
        self.handle=sdk.lib.replay_start(os.fsencode(b.POLICY))
        if not self.handle:raise RuntimeError(sdk.lib.replay_error().decode())
        self.initial=link.WARM(self.m,self.handle,case['hold'],'seated',.5,case['delay'])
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
        if self.last is None:raise ValueError('warmup')
        while cut and self.schedule[cut,1]:cut-=1
        self.cut=cut

    def close(self):
        if self.handle:
            sdk.lib.replay_close(self.handle)
            self.handle=None

    def warm(self,*args):
        self.state=copy.copy(self.initial[0])
        return (self.state,*self.initial[1:])

    def run(self,par,end=None):
        end=self.total if end is None else end
        span=slice(self.offset,end)
        schedule=self.schedule[span]
        raw=self.raw[span]
        active=np.flatnonzero(schedule[:,1]!=1)
        if not len(active)or active[0]or schedule[0,1]!=0:raise ValueError('first packet')
        actions=np.empty((len(active),16),'f')
        obs=np.empty((len(active),57),'f')
        feed={'par':np.asarray(par,dtype='f')[None]}
        index=0;failed=[]
        @link.bridge
        def predict(sensor,action):
            nonlocal index
            try:
                x=obs[index];x[:]=np.ctypeslib.as_array(sensor,shape=(57,))
                if index==0:x[41:]=self.last
                feed['obs']=x[None]
                y=link.engine.run(None,feed)[0][0]
                actions[index]=y
                np.ctypeslib.as_array(action,shape=(16,))[:]=y
                index+=1
                return 0
            except Exception as err:
                failed.append(err)
                return 1
        sdk.warmup=self.warm
        sdk.lib.offline_actor630(predict)
        try:
            warm,_,p,u,t,v=sdk.series(self.m,self.handle,raw,self.case['hold'],'seated',
                                       .5,self.case['delay'],schedule)
        except Exception:
            if failed:raise failed[0]
            raise
        finally:
            sdk.lib.offline_actor630(None)
            sdk.warmup=link.WARM
        if index!=len(active)or (obs[:,6:9]!=np.array([0.,0.,self.physical],'f')).any():
            raise ValueError('command history')
        if (obs[:,3]**2+obs[:,4]**2>.025).any()or (obs[:,5]>=-.85).any():
            raise ValueError('outside yaw engagement')
        # Include the held periods in motion and energy. Observation
        # features are aligned to the most recent actual SDK inference.
        idx=np.cumsum(schedule[:,1]!=1)-1
        return dict(obs=obs[idx],act=actions[idx],pose=p,cmd=u,tau=t,speed=v,warm=warm)

from .rotateB03 import facts,ROOT,ENG,REF,CFG,load_params

def calibrated(require_sdk=True):
    meta=read(ROOT/'b03yaw/audit.json')
    assert meta['engines']==facts() and meta['script']==sha(P/'rotateB03.py')
    assert sum(z['rows']for z in meta['results'])>=9000
    if require_sdk:
        data=read(ROOT/'packet.json')
        assert data['engines']==meta['engines'] and data['script']==sha(Path(__file__))
        assert data['steps']==2250 and len(data['files'])==3
    return meta['engines']

def check():
    torch.set_num_threads(1)
    params=load_params(CFG)[2].numpy()
    meta=calibrated(False)
    link.initialize(ENG/'b03a',{})
    cases=suite.scenarios(0,899071)
    files={}
    for d,tag in [(0,'nominal'),(4,'fixed4'),(8,'fixed8')]:
        case=cases[tag]
        test=TurnPackets(case,.05,750)
        try:new=test.run(params)
        finally:test.close()
        folder=P/'stage302/extended'/f'sa19af-60-{d}'
        file=folder/'physical_yaw-candidate.npz'
        prev=read(folder/'summary.json')['meta']
        if sha(REF)not in str(prev):raise ValueError(prev)
        with np.load(file,allow_pickle=False)as saved:
            for key,source in [('warmup','warm'),('poses','pose'),('commands','cmd'),('torque','tau')]:
                cur=new[source]
                np.testing.assert_array_equal(cur,saved[key][:len(cur)],err_msg=key)
        files[tag]=sha(file)
        print(tag,'exact',len(new['obs']),flush=True)
    save(ROOT/'packet.json',dict(engines=meta,script=sha(Path(__file__)),files=files,steps=2250))
if __name__=='__main__':check()
