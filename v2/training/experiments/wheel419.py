"""Read-only diagnostics for development batches. Compare with 1 kHz traces."""
from pathlib import Path
import ctypes as ct
import numpy as np
import mujoco as mj
from s10.contacts import WHEELS
from s10.batch import Starts
import baseline as b

lib=ct.CDLL(str(Path('build/wheel419.so').resolve()))
observe=lib.inspect_419
observe.argtypes=[ct.c_int]+[ct.c_void_p]*4
observe.restype=None

def geomids(m):
    result=[m.geom('floor').id]
    for leg in WHEELS:
        i=m.body(leg+'_wheel').id
        g,=[int(j)for j in np.flatnonzero(m.geom_bodyid==i)
           if m.geom_type[j] in (mj.mjtGeom.mjGEOM_CYLINDER,mj.mjtGeom.mjGEOM_CAPSULE,mj.mjtGeom.mjGEOM_SPHERE)]
        result.append(g)
    return result

def monitor(batch,steps):
    raw=batch.step
    out=np.full((steps,batch.n,16),np.nan,dtype='f')
    known=[geomids(m) for m in batch.starts.m]
    ids=np.array([known[j] for j in batch.ids],dtype=np.int32)
    if ids.shape!=(batch.n,5)or not ids.flags.c_contiguous:raise ValueError(ids.shape)
    k=0
    def step(actions,*args,**kw):
        nonlocal k
        r=raw(actions,*args,**kw)
        if k>=steps:raise ValueError('too many samples')
        observe(batch.n,batch.ms.ctypes.data,batch.ptr.ctypes.data,ids.ctypes.data,out[k].ctypes.data)
        k+=1
        return r
    batch.step=step
    return out

def summarize(history):
    if not np.isfinite(history).all():raise ValueError('invalid tire trace')
    h=history[150:].astype('d')
    z=h[:,:,:4]*1000.
    f=h[:,:,4:8];slip=h[:,:,8:12];s2=h[:,:,12:16]
    sumf=f.sum((0,2))
    # Conservative lift held for at least 5 percent of the steady interval.
    high=np.quantile(z,.95,axis=0)
    duty=(f>5.).mean(0)
    m=dict(clear_min=high.min(1),clear_max=high.max(1),
        duty_max=duty.max(1),duty_min=duty.min(1),
        slide=1000*slip.sum((0,2))/sumf,slip=1000*np.sqrt(s2.sum((0,2))/sumf),
        force_peak=f.max((0,2)),force_sd=f.sum(2).std(0),
        unload=(f.sum(2)<5.).sum(0))
    for j,k in enumerate(WHEELS):
        m['clear_'+k]=high[:,j]
        m['slide_'+k]=slip[:,:,j].sum(0)*1000/np.maximum(.001,f[:,:,j].sum(0))
    return m

def test(tag):
    p=Path('experiments/stage418/baseline418')/(tag+'.npz')
    with np.load(p,allow_pickle=False)as z:
        raw={k:z[k]for k in ('clearance','normal','slide','axle_slip','actions','obs')}
    init=Starts()
    batch=init.batch([0],1)
    h=monitor(batch,500)
    batch.obs[0,7]=.05
    for j,v in enumerate(raw['actions']):
        np.testing.assert_allclose(batch.obs[0],raw['obs'][j],atol=1.e-6,rtol=1.e-5)
        batch.step(v.reshape(1,-1))
    for j,k in enumerate(('clearance','normal','slide','axle_slip')):
        actual=h[:,0,j*4:j*4+4]
        expected=raw[k][19::20]
        print(tag,k,'max error',np.abs(actual-expected).max())
        np.testing.assert_allclose(actual,expected,rtol=2.e-6,atol=2.e-8)
    print(tag,*[round(float(x[0]),5)for x in list(summarize(h).values())[:8]])
if __name__=='__main__':
    for key in ('official','s392a','s416a'):test(key)
