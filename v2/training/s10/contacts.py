"""Measure wheel contact and chassis motion during the flat comparisons.

Record every 1 ms solve without modifying the integrator or policy. The
contact force and point Jacobian belong to the pre-integration state of
the Euler step. Pair them with that state's joint velocities. The floor
is static. Contact slip includes the compliant MuJoCo contact response.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import mujoco as mj
import baseline as b

AXES=('x','y','yaw')
ROLES=('official','candidate','matched','cruise')
WHEELS=('fl','fr','hl','hr')
def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()

class WheelMonitor:
    def __init__(self,model,frames):
        self.model=model
        self.floor=model.geom('floor').id
        if (int(model.opt.integrator)!=int(mj.mjtIntegrator.mjINT_EULER) or
            model.opt.timestep!=.001 or model.geom_bodyid[self.floor]!=0 or
            model.geom_type[self.floor]!=mj.mjtGeom.mjGEOM_PLANE):
            raise ValueError('Expected the flat SDK Euler model')
        self.ids={model.body(k+'_wheel').id:j for j,k in enumerate(WHEELS)}
        self.force=np.zeros((frames,4))
        self.slip2=np.zeros_like(self.force)
        self.height=np.zeros(frames)
        self.joint_speed=np.zeros((frames+1,16))
        self.velocity=np.empty(model.nv)
        self.jac=np.empty((3,model.nv))
        self.contact=np.empty(6)
        self.index=0

    def before(self,data):
        self.velocity[:]=data.qvel
        self.joint_speed[self.index]=data.qvel[6:22]

    def after(self,i,data):
        if self.index!=i:raise ValueError('Contact sample out of order')
        self.height[i]=data.qpos[2]
        self.joint_speed[i+1]=data.qvel[6:22]
        for j,c in enumerate(data.contact):
            g,h=c.geom
            if g!=self.floor and h!=self.floor:continue
            body=self.model.geom_bodyid[h if g==self.floor else g]
            if body not in self.ids:raise ValueError('Unexpected body touching ground')
            w=self.ids[body]
            mj.mj_contactForce(self.model,data,j,self.contact)
            normal=self.contact[0]
            if normal<0.:raise ValueError('negative normal force')
            mj.mj_jac(self.model,data,self.jac,None,c.pos,body)
            tangent=c.frame.reshape(3,3)[1:]@(self.jac@self.velocity)
            self.force[i,w]+=normal
            self.slip2[i,w]+=normal*(tangent@tangent)
        self.index+=1

def describe(normal,weighted_slip2,z):
    force=normal.sum(1)
    if not (np.isfinite(normal).all() and np.isfinite(weighted_slip2).all() and
            np.isfinite(z).all() and (normal>=0.).all() and (weighted_slip2>=0.).all()
            and len(normal)==len(z) and normal.shape==weighted_slip2.shape==(len(z),4)
            and force.sum()>0):
        raise ValueError('Invalid wheel contact data')
    return dict(mean_normal_N=float(force.mean()),peak_total_N=float(force.max()),
        peak_wheel_N=float(normal.max()),std_total_N=float(force.std()),
        vertical_range_mm=float(np.ptp(z)*1000.),vertical_std_mm=float(np.std(z)*1000.),
        duty=(normal>=5.).mean(0).tolist(),peak_N=normal.max(0).tolist(),
        mean_N=normal.mean(0).tolist(),no_support_ms=int(np.count_nonzero(force<5.)),
        slip_rms_m_s=float(np.sqrt(weighted_slip2.sum()/force.sum())))

def summarize(normal,slip2,z):
    if len(z)!=10000:raise ValueError('Expected exactly 10 seconds')
    return {name:describe(normal[s],slip2[s],z[s]) for name,s in
            [('all',slice(None)),('entry',slice(0,2000)),('steady',slice(2000,None))]}

def motor_loads(torque,velocity):
    """1 kHz joint speeds and mechanical work at the actuator output.

    With semi-implicit Euler the position increment over one millisecond
    is dt times the velocity *after* that update. Use the same convention
    as physics.cc. Negative work is reported as a positive magnitude.
    No electrical resistance, gearing efficiency or cooling is assumed.
    """
    v=np.asarray(velocity,dtype=float)
    tau=np.asarray(torque,dtype=float)
    if (v.shape!=(10001,16) or tau.shape!=(10000,16)
            or not np.isfinite(v).all() or not np.isfinite(tau).all()):
        raise ValueError('Expected 10 seconds of 16 torques and velocities, including the initial velocity')
    results={}
    for name,s in [('all',slice(None)),('entry',slice(0,2000)),('steady',slice(2000,None))]:
        x,y=tau[s],v[1:][s]
        p=x*y
        results[name]=dict(torque_rms_Nm=np.sqrt(np.mean(x*x,0)).tolist(),
            speed_rms_rad_s=np.sqrt(np.mean(y*y,0)).tolist(),
            speed_peak_rad_s=np.abs(y).max(0).tolist(),
            positive_work_J=(np.maximum(p,0).sum(0)*.001).tolist(),
            negative_work_abs_J=(np.maximum(-p,0).sum(0)*.001).tolist(),
            abs_power_W=np.abs(p).mean(0).tolist(),
            peak_abs_power_W=np.abs(p).max(0).tolist())
    return results

def run(spec):
    role,key,policy,cmd,trace,out=spec
    model=b.load_model()
    monitor=WheelMonitor(model,10000)
    row,history=b.trial(model,b.policy_session(policy),'flat',np.asarray(cmd,'f'),monitor=monitor)
    if monitor.index!=10000:raise ValueError('Incomplete sample')
    if trace is not None:
        with np.load(trace,allow_pickle=False) as saved:
            for k,v in history.items():
                np.testing.assert_array_equal(saved[k],v,err_msg=f'Changed {role} {key} {k}')
    name=role+'-'+key+'.npz'
    data=out/name
    np.testing.assert_array_equal(monitor.joint_speed[::20],history['joint_speed'])
    tau=history['joint_torque']
    np.savez_compressed(data,normal=monitor.force,slip2=monitor.slip2,height=monitor.height,
                        speed=monitor.joint_speed,torque=tau)
    subset=history['body_increments'][100:]/.02
    dv=np.diff(history['joint_speed'][100:,b.TO_POLICY[:12]],axis=0)
    gyro=4.*history['obs'][100:,:2]
    return role,key,dict(command=cmd,body=row['mean_body'],steady=row['steady_mean_body'],
        steady_delta_rms=float(np.sqrt(np.mean(dv**2))),steady_rate_sd=subset.std(0).tolist(),
        steady_gyro_xy=float(np.sqrt(np.mean(np.sum(gyro**2,axis=1)))),file=name,sha256=digest(data),
        reference_sha256=None if trace is None else digest(trace),
        metrics=summarize(monitor.force,monitor.slip2,monitor.height),joint_order=b.NAMES,
        motors=motor_loads(tau,monitor.joint_speed))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--traces',type=Path,nargs=2,required=True,help='official and candidate flat trace directories')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    cal=json.loads(a.calibration.read_text())
    if cal['official_sha256']!=b.POLICY_SHA256 or digest(b.POLICY)!=b.POLICY_SHA256:
        raise ValueError('Wrong official reference')
    a.out.mkdir(parents=True,exist_ok=True)
    tasks=[]
    out=dict(official_sha256=b.POLICY_SHA256,candidate_sha256=digest(a.policy),
        calibration_sha256=digest(a.calibration),wheels=WHEELS,dt=.001,steady_from_s=2,seconds=10,
        runtime=b.runtime_version(),axes={k:{} for k in AXES})
    for i,key in enumerate(AXES):
        for j,role in enumerate(ROLES):
            path=a.policy if role=='candidate' else b.POLICY
            cmd=(.05*np.eye(3)[i]).tolist()
            if j>=2:cmd=cal['selected' if role=='matched' else 'cruise'][key]['cmd']
            trace=None if j>=2 else a.traces[j]/('physical_'+key+'.npz')
            tasks.append((role,key,path,cmd,trace,a.out))
    with mp.get_context('fork').Pool(a.workers) as pool:
        for role,key,t in pool.imap(run,tasks):
            if role in ('matched','cruise'):
                ref=cal['selected' if role=='matched' else 'cruise'][key]
                np.testing.assert_allclose(t['body'],ref['velocity'],atol=1.e-6,rtol=0.)
                np.testing.assert_allclose(t['steady'],ref['steady'],atol=1.e-6,rtol=0.)
            out['axes'][key][role]=t
            s=t['metrics']['steady']
            print(key,role,'peak N, std N, slip m/s, height mm',
                  np.round([s['peak_wheel_N'],s['std_total_N'],s['slip_rms_m_s'],s['vertical_range_mm']],4),
                  flush=True)
    (a.out/'summary.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')

if __name__=='__main__':main()

