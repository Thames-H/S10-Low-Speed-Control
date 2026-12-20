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

def rows(o,target):
    p=o['slow_lateral'] if target==.025 else o['parameters']['lateral']
    return np.array([p.get(k,CONFIG[k][2])for k in KEYS],'f')

class Packets:
    def __init__(self,case,target,n,cut=0):
        dom=suite.Domain(**case['physics'])
        self.m=b.load_model(wheel_shape=dom.wheel_shape)
        dom.apply(self.m)
        self.case=case;self.target=target;self.total=n
        if target not in (.025,.05)or n>750 or n<1:raise ValueError('lateral profile')
        inputs,schedule=suite.packets(1,case,15)
        inputs[:,1]=np.float32(2.*target)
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
        if index!=len(active)or (obs[:,6:9]!=np.array([0.,self.target,0.],'f')).any():
            raise ValueError('command history')
        if (obs[:,3]**2+obs[:,4]**2>.025).any()or (obs[:,5]>=-.85).any():
            raise ValueError('outside lateral engagement')
        # Include the held periods in motion and energy. Observation
        # features are aligned to the most recent actual SDK inference.
        idx=np.cumsum(schedule[:,1]!=1)-1
        return dict(obs=obs[idx],act=actions[idx],pose=p,cmd=u,tau=t,speed=v,warm=warm)

    def cache(self,par):
        if self.offset or self.cut<=0:raise ValueError('invalid restart')
        x=self.run(par,self.cut)
        self.offset=self.cut
        self.initial=(copy.copy(self.state),x['cmd'][-1].copy(),*self.initial[2:])
        self.last=x['act'][-1].copy()
        self.first=x
        return x

    def check(self,par):
        complete=self.run(par)
        prefix=self.cache(par)
        suffix=self.run(par)
        for key in complete:
            if key=='warm':
                np.testing.assert_array_equal(complete[key],prefix[key])
                continue
            front=prefix[key][:-1]if key in ('pose','speed')else prefix[key]
            np.testing.assert_array_equal(complete[key],np.concatenate((front,suffix[key]),0),err_msg=key)
        return complete

def audit(a):
    torch.set_num_threads(1)
    net=P/('stage'+a.native[:3])/a.native
    for group in ('b','d'):
        ref=read(net/(a.native[:3]+group+'.json'))
        if (ref['compiled']!=sha(net/'model.so') or ref['inputs']!=sha(net/'spec.json') or
            ref['runner']!=sha(Path('build/native613.so')) or sum(v[2] for v in ref['tests'])<9000):
            raise ValueError('run stress verification first')
    path=Path('models')/(a.tag+'.onnx')
    obj=read(path.with_suffix('.json'))
    assert obj['policy_sha256']==sha(path)
    cases=suite.scenarios(30,899071)
    link.initialize(net,{})
    results=[]
    tic=time.monotonic()
    for target,root,part in [(.025,P/'stage665'/a.half,''),(.05,P/'stage470'/a.full,'-y')]:
        par=rows(obj,target)
        for name in a.scenes:
            case=cases[name]
            test=Packets(case,target,750,92)
            try:data=test.check(par)
            finally:test.close()
            f=root/(name+part+'-'+a.tag+'.npz')
            common=dict(pose=data['pose'],speed=data['speed'],raw=test.raw,warm=data['warm'],
                        schedule=test.schedule)
            if target==.05:
                common.update(target=data['cmd'][:,(1,3)],square=(data['tau']**2).mean(1))
            else:
                common.update(target=data['cmd'][:,1],torque2=(data['tau']**2).mean(1))
            with np.load(f,allow_pickle=False)as z:
                for k,v in common.items():np.testing.assert_array_equal(v,z[k],err_msg=f'{name}/{k}')
            results.append(dict(name=name,source=sha(f),target=target,steps=750,offset=test.offset))
            print('exact',name,target,test.offset,round(time.monotonic()-tic,1),flush=True)
    save(net/(a.out+'.json'),dict(model=sha(path),engine=sha(net/'model.so'),source=sha(Path(__file__)),
            runner=sha(link.RUNNER),harness=sha(Path(sdk.__file__)),tests=results))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',default='706a')
    p.add_argument('--out',required=True)
    p.add_argument('--tag',default='s692af')
    p.add_argument('--half',default='665c');p.add_argument('--full',default='692a')
    p.add_argument('--scenes',nargs='+',default=['nominal','fixed8','mix_003','mix_005',
                'mix_011','mix_023','mix_027'])
    audit(p.parse_args())
