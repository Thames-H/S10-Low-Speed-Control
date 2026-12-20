"""Measure signed front-right motor effort from the standing start.

The instrumented library is local to this experiment. The standard
physics library and its public methods are untouched. Verify identical
state, history and RMS signals before using its additional trace.
"""
import copy,ctypes as ct
from pathlib import Path
import argparse,subprocess,tempfile
import numpy as np
import mujoco
import baseline as b
from s10.batch import Starts
from .seed640 import link

LIB=Path('build/record917.so')
def build():
    root=Path(mujoco.__file__).resolve().parent
    if mujoco.mj_version()!=337:raise RuntimeError('need MuJoCo 3.3.7')
    src=Path('s10/physics.cc').read_text()
    key='if constexpr(boxes)contact_sample<true>(m,d,nullptr,ground+4*sub);'
    if src.count(key)!=1:raise ValueError('unexpected step recorder')
    src=src.replace(key,'if constexpr(boxes)ground[4*sub]=float(d->qfrc_actuator[6+7]);')
    src=src.replace('void step_boxes(','void record_front(')
    LIB.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LIB.parent)as temp:
        out=Path(temp)/'record917.so'
        subprocess.run(['g++','-x','c++','-std=c++17','-fPIC','-shared','-O3','-fopenmp',
              '-Wall','-Wextra','-Werror','-I'+str(root/'include'),'-','-L'+str(root),
              '-Wl,-rpath,'+str(root),'-l:libmujoco.so.3.3.7','-o',str(out)],input=src.encode(),check=True)
        out.replace(LIB)
    print('built',LIB)

class Standing:
    def __init__(self,target,ticks):
        if target not in (.025,.05)or not 10<=ticks<=750:raise ValueError('lateral request')
        self.initial=Starts()
        self.initial.obs[0,7]=target
        self.ticks=ticks
        self.samples=np.empty((20,4),dtype='f')
        self.lib=ct.CDLL(str(LIB.resolve()))
        if self.lib.version()!=337 or self.initial.decimation!=20:raise RuntimeError('library mismatch')
        self.step=self.lib.record_front
        self.step.restype=None
        self.step.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
        self.saved=None

    def run(self,row=None,upto=None,slot=0,save=(),verify=False):
        endpoint=self.ticks if upto is None else upto
        if not 0<=slot<endpoint<=self.ticks:raise ValueError((slot,endpoint))
        sim=self.initial.batch([0],1)
        if slot:
            saved=self.anchors[slot]
            sim.ds[0]=copy.copy(saved[0])
            sim.ptr[0]=sim.ds[0]._address
            sim.obs[:]=saved[1]
        out=np.empty((endpoint-slot,48),'f')
        if row is None:official=b.policy_session(b.POLICY)
        else:feed={'obs':sim.obs,'par':np.asarray(row,dtype='f')[None]}
        if verify:
            if slot:raise ValueError('require the full history for the cross-check')
            ref=self.initial.batch([0],1)
        for j in range(slot,endpoint):
            if j in save:self.anchors[j]=(copy.copy(sim.ds[0]),sim.obs.copy())
            if row is None:
                act=official.run(None,{'obs':sim.obs})[0]
            else:act=link.engine.run(None,feed)[0]
            if act.shape!=(1,16)or act.dtype!=np.float32 or not act.flags.c_contiguous:
                raise ValueError('bad action')
            self.step(1,1,sim.ms.ctypes.data,sim.ptr.ctypes.data,act.ctypes.data,
                sim.obs.ctypes.data,sim.out.ctypes.data,sim.config.ctypes.data,20,self.samples.ctypes.data)
            out[j-slot,:28]=sim.out[0,:28]
            out[j-slot,28:]=self.samples[:,0]
            if verify:
                ref.step(act)
                np.testing.assert_array_equal(sim.out,ref.out)
                np.testing.assert_array_equal(sim.obs,ref.obs)
                np.testing.assert_array_equal(sim.ds[0].qvel,ref.ds[0].qvel)
                np.testing.assert_array_equal(sim.ds[0].qpos,ref.ds[0].qpos)
        np.testing.assert_allclose(np.square(out[:,28:].astype('d')).mean(1),out[:,19],atol=1.e-14,rtol=3.e-7)
        return out

    def probe(self,job,intervals):
        name,row,i,step,lo,hi=job
        if i<0:return name,i,self.run(row)
        if self.saved is None or not np.array_equal(self.saved[0],row):
            self.anchors={}
            y=self.run(row,save={u for u,v in intervals})
            self.saved=(row.copy(),y,set())
        _,ref,checked=self.saved
        if (lo,hi) not in checked:
            np.testing.assert_array_equal(self.run(row,hi,lo),ref[lo:hi])
            checked.add((lo,hi))
        pair=[]
        for val in step[1:]:
            proposal=row.copy()
            proposal[int(step[0])]=val
            pair.append(self.run(proposal,hi,lo))
        return name,i,np.stack(pair)

def test():
    for target in (.05,.025):
        sim=Standing(target,277)
        sim.anchors={}
        hist=sim.run(verify=True,save={7,55,119,207})
        for pos in sim.anchors:
            np.testing.assert_array_equal(sim.run(slot=pos),hist[pos:])
        print('exact standing restart',target,len(hist),len(sim.anchors),'FR rms',np.sqrt(hist[:,19].mean()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skip-build',action='store_true')
    if not p.parse_args().skip_build:build()
    test()
