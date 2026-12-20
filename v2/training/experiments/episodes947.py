"""Restart a development episode at a recorded SDK command boundary.

This module is for training, never for validating a release. Every segment
is first compared at full precision with the uninterrupted SDK trace. New
candidates act on the regular 57 values, with no label or state injection.
Only the very first previous action is restored from the saved observation.
"""
from pathlib import Path
import argparse,copy,ctypes as ct,hashlib,json,os,time
import numpy as np
import baseline as b
from s10.control import KEYS,CONFIG
from s10 import sdk_replay as sdk
from . import sdk630 as link
from .grip708 import measure

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def loadparams(path):
    info=json.loads(path.read_bytes())
    return {label:np.array([values.get(k,CONFIG[k][2])for k in KEYS],dtype='f')
        for label,values in zip(('x','y','yaw','slow'),[*(info['parameters'][k]for k in
            ('forward','lateral','turn')),info['slow_lateral']])}

class Episode:
    def __init__(self,folder,name,policy=Path('models/s932af.json')):
        meta=json.loads((folder/'results.json').read_bytes())
        if sha(policy.with_suffix('.onnx'))!=meta['controller']:raise ValueError('reference policy')
        rec=meta['runs'][name]
        path=folder/(name+'.npz')
        if sha(path)!=rec['sha256']:raise ValueError('reference episode')
        with np.load(path)as d:self.row={k:d[k]for k in d.files}
        self.par=loadparams(policy)
        self.m=b.load_model('flat')
        self.delay=rec['delay']
        self.index={j:(tag,k)for tag,j,k in rec['sections']}
        sdk.lib.offline_actor630(None)
        self.handle=sdk.lib.replay_start(os.fsencode(b.POLICY))
        if not self.handle:raise RuntimeError(sdk.lib.replay_error().decode())
        d,prev,*self.hist=link.WARM(self.m,self.handle,5,'seated',.5,self.delay)
        self.starts={}
        for j,action in enumerate(self.row['commands']):
            if j in self.index:self.starts[j]=(copy.copy(d),prev.copy())
            if self.delay:sdk.step(self.m,d,prev,self.delay)
            sdk.step(self.m,d,action,20-self.delay)
            prev=action
        if len(self.index)!=len(self.starts):raise ValueError('missing start')
    def close(self):
        if self.handle:
            sdk.lib.replay_close(self.handle)
            self.handle=None
    def run(self,j,change=None,alter=None,verify=False,end=None,selector=None):
        label,k=self.index[j]
        if end is not None:k=min(k,end) if selector is None else end
        values=self.par[label].copy() if selector is None else None
        if change:
            for key,val in change.items():values[KEYS.index(key)]=val
        par=values[None] if selector is None else None
        reference=self.row
        inputs=reference['inputs'][j:k]
        d,prev=self.starts[j]
        span=len(inputs)
        if span<1:raise ValueError('empty episode')
        obs=np.empty((span,57),'f');act=np.empty((span,16),'f')
        n=0;failed=[]
        @link.bridge
        def process(sensor,action):
            nonlocal n
            try:
                x=obs[n];x[:]=np.ctypeslib.as_array(sensor,shape=(57,))
                if n==0:x[41:]=reference['obs'][j,41:]
                selected=par if selector is None else selector(x)
                y=link.engine.run(None,{'obs':x[None],'par':selected})[0][0]
                if alter is not None:y=alter(x,y)
                act[n]=y
                np.ctypeslib.as_array(action,shape=(16,))[:]=y
                n+=1
                return 0
            except Exception as e:
                failed.append(e);return 1
        sdk.lib.offline_actor630(process)
        sdk.warmup=lambda *args:(copy.copy(d),prev.copy(),*self.hist)
        try:
            _,_,p,u,t,v=sdk.series(self.m,self.handle,inputs,5,'seated',.5,self.delay)
        except Exception:
            if failed:raise failed[0]
            raise
        finally:
            sdk.lib.offline_actor630(None);sdk.warmup=link.WARM
        if n!=span:raise ValueError('missing tick')
        if verify:
            for key,val in [('obs',obs),('act',act),('poses',p),('commands',u),
                            ('velocity',v),('tau2',(t*t).mean(1))]:
                ref=reference[key][j:j+len(val)]
                if val.tobytes()!=ref.tobytes():
                    bad=np.where((val!=ref).reshape(len(val),-1).any(1))[0]
                    i=bad[0] if len(bad) else 0
                    raise ValueError((label,j,key,len(bad),i,abs(val[i]-ref[i]).max(),
                                      abs(act[0]-reference['act'][j]).max()))
        raw=dict(pose=p,tau=t,obs=obs,speed=v,act=act,cmd=u)
        return measure(raw),raw

def main(a):
    tic=time.monotonic()
    link.initialize(a.net,{})
    for name in a.tests:
        sim=Episode(a.folder,name,a.policy)
        try:
            for j,(tag,k)in sim.index.items():
                if tag not in sim.par:continue
                row,raw=sim.run(j,verify=True)
                print('verified',name,j,tag,len(row),np.round(1e3*row[:,:3].mean(0),3),
                      round(time.monotonic()-tic,2),flush=True)
        finally:sim.close()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--net',type=Path,default=Path('experiments/stage905/905a'))
    p.add_argument('--folder',type=Path,default=Path('experiments/stage945/945b'))
    p.add_argument('--policy',type=Path,default=Path('models/s932af.json'))
    p.add_argument('--tests',nargs='+',default=['switch-4','repeat-4'])
    main(p.parse_args())
