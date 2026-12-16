"""Synthetic joint targets from the pinned S10 MuJoCo rigid-body model.

Canonicalize front/rear and left/right legs. Contact point is the lower outer
rim when the wheel is cambered towards the center. Loads are vertical in the
base frame. No floating-base accelerations are included in this local prior.
"""
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
import mujoco as mj
import baseline as b

SIDES = np.array([1.,-1.,1.,-1.])
FRONT = np.array([1.,1.,-1.,-1.])
SIGN = np.stack([SIDES,FRONT,FRONT],axis=-1)
def generate(n,seed):
    model=b.load_model()
    d=b.initial_state(model,'flat')
    d.qpos[2]=1.
    wheel_ids = [model.body(a+'_wheel').id for a in ('fl','fr','hl','hr')]
    x=np.empty((n,4,10),dtype=np.float64)
    rng=np.random.default_rng(seed)
    x[:,:,0]=rng.uniform(.001,.38,(n,4))       # side * hipx
    x[:,:,1]=rng.uniform(.15,1.27,(n,4))       # front * knee
    x[:,:,2]=rng.uniform(-.11,.11,(n,4))       # front * (hipy + knee/2)
    x[:,:,3]=np.clip(rng.uniform(-20,125,(n,4)),0,118)
    x[:,:,4:7]=rng.uniform(-1,1,(n,4,3))*[.9,2.8,.22]
    x[:,:,7:]=rng.uniform(-1,1,(n,4,3))*[20.,65.,4.]
    x[rng.random(n)<.3,:,4:]=0.   # stationary support, including ordinary rolling
    x[rng.random(n)<.4,:,2]=0.
    q=x[:,:,:3].copy()
    qd=x[:,:,4:7].copy()
    qdd=x[:,:,7:].copy()
    def to_joint(v):
        v=v[:,:,[0,2,1]].copy()
        v[:,:,1]-=.5*v[:,:,2]
        return v*SIGN
    q,qd,qdd=map(to_joint,(q,qd,qdd))
    disp=np.zeros((n,4,3))
    a=x[:,:,0]
    disp[:,:,1]=SIDES*(.0185*np.cos(a)-.081*np.sin(a))
    disp[:,:,2]=-.081*np.cos(a)-.0185*np.sin(a)
    y=np.empty((n,4,3))
    inv=np.empty(model.nv)
    jac=np.empty((3,model.nv))
    start=time.monotonic()
    joint_pos=d.qpos[7:].reshape(4,4)
    joint_vel=d.qvel[6:].reshape(4,4)
    joint_acc=d.qacc[6:].reshape(4,4)
    for i in range(n):
        joint_pos[:,:3]=q[i]
        joint_vel[:,:3]=qd[i]
        joint_acc[:,:3]=qdd[i]
        # wheel spin cancels the sagittal rotation of the distal link
        joint_vel[:,3]=-qd[i,:,1:].sum(-1)
        joint_acc[:,3]=-qdd[i,:,1:].sum(-1)
        mj.mj_fwdPosition(model,d)
        mj.mj_fwdVelocity(model,d)
        mj.mj_rne(model,d,1,inv)
        for j,wid in enumerate(wheel_ids):
            mj.mj_jac(model,d,jac,None,d.xpos[wid]+disp[i,j],wid)
            start_idx=6+4*j
            span=slice(start_idx,start_idx+3)
            y[i,j]=(inv[span]-x[i,j,3]*jac[2,span])*SIGN[j]
        if (i+1)%20000==0:print(i+1,'configurations',round(time.monotonic()-start,2),'s',flush=True)
    if not np.isfinite(y).all() or np.abs(y).max()>30:
        raise RuntimeError('Check inverse dynamics targets')
    return x.reshape(-1,10).astype('f'),y.reshape(-1,3).astype('f')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--samples',type=int,default=131072,help='Number of four-leg configurations')
    ap.add_argument('--seed',type=int,default=6007)
    ap.add_argument('--out',type=Path,default=Path('experiments/inverse.npz'))
    args=ap.parse_args()
    x,y=generate(args.samples,args.seed)
    print('Data',x.shape,y.shape,'mean',y.mean(0),'std',y.std(0),'range',y.min(0),y.max(0))
    args.out.parent.mkdir(exist_ok=True,parents=True)
    np.savez(args.out,x=x,y=y,seed=args.seed,revision=b.REV)
    print(args.out,hashlib.sha256(args.out.read_bytes()).hexdigest())
if __name__=='__main__':
    main()
