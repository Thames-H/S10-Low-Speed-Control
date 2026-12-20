"""Run the unchanged branch compiler and split its ONNX comparison by row."""
import os,time,multiprocessing as mp
import numpy as np
from s10 import branch
import baseline as b

def session(source,output):
    global reference,fast
    reference=b.policy_session(source);fast=b.policy_session(output)
def compare(rows):
    data=[{'obs':o[None]}for o in rows]
    def pred(actor):return np.vstack([actor.run(None,x)[0]for x in data])
    y,z=pred(reference),pred(fast)
    peak=float(np.max(abs(y-z)))
    if not np.isfinite(z).all() or not np.array_equal(y,z):raise AssertionError(('changed actions',peak))
    return len(data),peak
def verify(source,out,folders):
    rng=np.random.default_rng(650)
    obs=rng.uniform(-1.,1.,(1200,57)).astype('f')
    obs[:,5]=-1.
    obs[:,3:5]*=.04
    obs[100:800,6:9]*=.12
    obs[800:,6:9]=np.eye(3,dtype='f')[np.arange(400)%3]*np.linspace(.0,.27,400)[:,None]
    obs[900::2,3]=.4
    samples=[obs]
    for folder in folders:
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as f:
                if 'obs' in f:samples.append(f['obs'])
    x=np.vstack(samples)
    workers=int(os.environ.get('S10_TEST_PROCESSES','4'))
    if not 1<=workers<=32:raise ValueError('worker count')
    print('rows',len(x),'workers',workers,flush=True)
    n=0;peak=0.;tic=time.monotonic()
    with mp.get_context('fork').Pool(workers,initializer=session,initargs=(source,out))as pool:
        for j,(count,err)in enumerate(pool.imap_unordered(compare,[x[i:i+180]for i in range(0,len(x),180)])):
            n+=count;peak=max(peak,err)
            if j%10==0 or n==len(x):print('exact',n,len(x),round(time.monotonic()-tic,1),flush=True)
    if n!=len(x):raise ValueError('missing rows')
    return n,peak

if __name__=='__main__':
    branch.verify=verify
    branch.main()
