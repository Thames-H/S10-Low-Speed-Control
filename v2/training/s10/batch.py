"""Batch of independent SDK-compatible S10 MuJoCo environments."""
from dataclasses import dataclass
from pathlib import Path
import ctypes as ct
import copy
import numpy as np
import mujoco as mj
import baseline as b

_lib=ct.CDLL(str(Path('build/physics.so').resolve()))
_lib.step_all.restype=None
_lib.step_all.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6+[ct.c_int]
_lib.step_contact.restype=None
_lib.step_contact.argtypes=_lib.step_all.argtypes+[ct.c_void_p]
_lib.step_boxes.restype=None
_lib.step_boxes.argtypes=_lib.step_contact.argtypes
if _lib.version()!=mj.mj_version() or mj.mj_version()!=337:
    raise RuntimeError('Build against the same MuJoCo library as Python')
@dataclass(frozen=True)
class Domain:
    friction:float=1.
    mass:float=0.
    com:float=0.
    kp:float=1.
    kd:float=1.
    wheel:float=1.
    latency:int=0
    loss:float=0.
    arm:float=0.
    solref:float=1.
    gravity_x:float=0.
    gravity_y:float=0.
    sensor:float=0.
    wheel_shape:str='cylinder'
    # Tilt the actual ground plane so the IMU still measures vertical
    # gravity. Positive grade means increasing height along that axis.
    incline_x_deg:float=0.
    incline_y_deg:float=0.
    # Additional passive resistance on the 12 leg joints only. These
    # are stress-test values, not an identification of the real motors.
    leg_loss:float=0.  # N m, MuJoCo frictionloss
    leg_drag:float=0.  # N m s / rad

    def floor_orientation(self):
        if self.incline_x_deg and self.incline_y_deg:
            raise ValueError('Use a single inclination axis')
        if max(abs(self.incline_x_deg),abs(self.incline_y_deg))>10.:
            raise ValueError('This fixture only measures shallow gradients')
        x,y=np.deg2rad([self.incline_x_deg,self.incline_y_deg])
        return (np.array([np.cos(.5*(x+y)),np.sin(y*.5),-np.sin(x*.5),0.]),
                np.array([-np.sin(x),-np.sin(y),np.cos(x+y)]))

    def apply(self,model):
        if not all(np.isfinite(z) and z>=0 for z in (self.leg_loss,self.leg_drag)):
            raise ValueError('Use finite nonnegative leg resistance')
        # All SDK collision geometries have friction 1. MuJoCo uses the
        # larger sliding coefficient of the pair, so adjust both sides.
        model.geom_friction[:,0]=self.friction
        model.geom_solref[:,0]*=self.solref
        model.body_mass[1]+=self.mass
        model.body_ipos[1,1]+=self.com
        model.dof_armature[6:22]+=self.arm
        model.dof_frictionloss[9:22:4]+=self.loss
        if self.leg_loss or self.leg_drag:
            legs=6+b.TO_POLICY[:12]
            model.dof_frictionloss[legs]+=self.leg_loss
            model.dof_damping[legs]+=self.leg_drag
        model.opt.gravity[:2]=[self.gravity_x,self.gravity_y]
        if self.incline_x_deg or self.incline_y_deg:
            floor=model.geom('floor')
            if model.geom_type[floor.id]!=mj.mjtGeom.mjGEOM_PLANE or floor.pos.any():
                raise ValueError('Expected a plane through the origin')
            floor.quat[:]=self.floor_orientation()[0]
            # An initially unrotated static plane may have been compiled
            # as aligned with the world body. Clear that optimization.
            model.geom_sameframe[floor.id]=mj.mjtSameFrame.mjSAMEFRAME_NONE
        mj.mj_setConst(model,mj.MjData(model))
    def config(self):
        return np.array([self.kp,self.kd,self.wheel,self.latency],np.float32)

def prepare(model,sess,cfg=Domain(),settle=5,scene='flat',xy=None,heading=0.):
    d=b.initial_state(model,scene)
    if cfg.incline_x_deg or cfg.incline_y_deg:
        if scene!='flat' or xy is not None or heading:
            raise ValueError('Use the common upright pose for inclines')
        rot,normal=cfg.floor_orientation()
        np.testing.assert_allclose(d.geom('floor').xmat.reshape(3,3)[:,2],normal,atol=1.e-9)
        d.qpos[:3]=.43*normal
        d.qpos[3:7]=rot
        mj.mj_forward(model,d)
    if xy is not None or heading:
        if xy is not None:d.qpos[:2]=xy
        d.qpos[3:7]=[np.cos(heading*.5),0.,0.,np.sin(heading*.5)]
        mj.mj_forward(model,d)
    prev=np.zeros(16,np.float32)
    last_q=np.zeros(16);last_v=np.zeros(16)
    q,dq=d.qpos[7:23],d.qvel[6:22]
    cmd=np.zeros(3,np.float32)
    decimation=round(.02/model.opt.timestep)
    wheel_idx=np.arange(3,16,4)
    for n in range(round(settle*50)):
        o=b.observation(d,cmd,prev)
        prev=sess.run(['actions'],{'obs':o})[0][0]
        qdes,vdes,kp,kd=b.setpoints(prev,n)
        kp=kp*cfg.kp
        kd=kd.copy();kd[wheel_idx]*=cfg.wheel;kd[b.TO_POLICY[:12]]*=cfg.kd
        for s in range(decimation):
            if s<cfg.latency:
                d.ctrl[:]=kp*(last_q-q)+kd*(last_v-dq)
            else:
                d.ctrl[:]=kp*(qdes-q)+kd*(vdes-dq)
            mj.mj_step(model,d)
        last_q,last_v=qdes,vdes
    height=(cfg.floor_orientation()[1]@d.qpos[:3] if cfg.incline_x_deg or cfg.incline_y_deg else d.qpos[2])
    if np.any(d.warning.number) or height<.28 or abs(d.qpos[3])<.15 and heading==0:
        raise ValueError('Failed to establish upright start '+str(cfg))
    return d,b.observation(d,cmd,prev)[0].copy()

class Starts:
    def __init__(self,domains=(Domain(),),dt=.001,settle=5):
        times=np.broadcast_to(np.asarray(settle),(len(domains),))
        if not np.isfinite(times).all() or np.any(times<0):
            raise ValueError('Invalid settling time')
        self.domains=domains
        self.m=[]
        self.starts=[]
        self.obs=[]
        self.configs=[]
        self.decimation=round(.02/dt)
        if abs(self.decimation*dt-.02)>1e-8:raise ValueError('Invalid substep')
        sess=b.policy_session(b.POLICY)
        models={}
        for dom,seconds in zip(domains,times):
            if dom.wheel_shape not in models:models[dom.wheel_shape]=b.load_model(wheel_shape=dom.wheel_shape)
            m=copy.copy(models[dom.wheel_shape])
            m.opt.timestep=dt
            if dom!=Domain():dom.apply(m)
            state,obs=prepare(m,sess,dom,float(seconds))
            self.m.append(m);self.starts.append(state);self.obs.append(obs)
            self.configs.append(dom.config())
        self.obs=np.stack(self.obs)
        self.configs=np.stack(self.configs)
    def batch(self,ids,threads=6):
        return Batch(self,ids,threads)

class Batch:
    def __init__(self,starts,ids,threads):
        self.starts=starts
        self.ids=np.asarray(ids,dtype=int)
        self.n=len(self.ids)
        self.threads=min(threads,self.n)
        self.ms=np.asarray([starts.m[i]._address for i in ids],dtype=np.intp)
        self.config=np.ascontiguousarray(starts.configs[ids])
        self.out=np.empty((self.n,48),dtype='f')
        self.reset()
    def reset(self):
        self.ds=[copy.copy(self.starts.starts[i]) for i in self.ids]
        self.ptr=np.asarray([d._address for d in self.ds],dtype=np.intp)
        self.obs=np.ascontiguousarray(self.starts.obs[self.ids])
        return self.obs
    def step(self,actions,contact=None,*,boxes=None):
        if not (actions.dtype==np.float32 and actions.shape==(self.n,16) and actions.flags.c_contiguous):
            raise ValueError('Need a contiguous float32 matrix with 16 columns')
        args=(self.n,self.threads,self.ms.ctypes.data,self.ptr.ctypes.data,actions.ctypes.data,
              self.obs.ctypes.data,self.out.ctypes.data,self.config.ctypes.data,self.starts.decimation)
        if boxes is not None:
            if (contact is not None or boxes.dtype!=np.float32 or
                    boxes.shape!=(self.n,self.starts.decimation,4) or
                    not boxes.flags.c_contiguous or not boxes.flags.writeable):
                raise ValueError('Need a dedicated float32 array with four wheel loads per substep')
            _lib.step_boxes(*args,boxes.ctypes.data)
        elif contact is None:
            _lib.step_all(*args)
        else:
            if not (contact.dtype==np.float32 and contact.shape==(self.n,10) and
                    contact.flags.c_contiguous and contact.flags.writeable):
                raise ValueError('Need a writable, contiguous float32 contact matrix with 10 columns')
            _lib.step_contact(*args,contact.ctypes.data)
        return self.out

def check(policy,folder,benchmark=False):
    import time
    import hashlib,json
    if hashlib.sha256(policy.read_bytes()).hexdigest()!=json.loads((folder/'summary.json').read_text())['meta']['policy_sha256']:
        raise ValueError('Replay and model hashes do not match')
    starts=Starts()
    batch=starts.batch([0]*3,3)
    batch.obs[:,6:9]=np.eye(3)*.05
    sess=b.policy_session(policy)
    samples=np.empty((500,3,48))
    ref=[np.load(folder/('physical_'+k+'.npz')) for k in ('x','y','yaw')]
    actions=np.stack([t['actions'] for t in ref],axis=1)
    obs=np.stack([t['obs'] for t in ref],axis=1)
    for i in range(500):
        np.testing.assert_allclose(batch.obs,obs[i],atol=1e-6)
        a=np.vstack([sess.run(None,{'obs':o[None]})[0] for o in batch.obs])
        np.testing.assert_allclose(a,actions[i],atol=1e-6)
        samples[i]=batch.step(a)
    for i,t in enumerate(ref):
        np.testing.assert_allclose(samples[:,i,:3],t['body_increments']*50,atol=1e-6)
        np.testing.assert_allclose(samples[:,i,12:28],np.mean(t['joint_torque'].reshape(500,20,16)**2,1),atol=1e-5)
    print('Native engine matches 1500 policy ticks of independent Python trajectories')
    if not benchmark:return
    for cores in [1,4,6,8]:
        batch=starts.batch([0]*64,cores)
        before=time.monotonic()
        for a in actions[:50]:
            batch.step(np.repeat(a[:1],64,axis=0))
        print('workers',cores,'policy steps/s',round(3200/(time.monotonic()-before)))
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--policy',type=Path,default=Path('models/s10_low_speed.onnx'))
    ap.add_argument('--traces',type=Path,default=Path('results/final-flat'))
    ap.add_argument('--benchmark',action='store_true')
    args=ap.parse_args()
    check(args.policy,args.traces,args.benchmark)
