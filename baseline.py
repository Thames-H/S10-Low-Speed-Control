"""CPU-only S10 replay. No command transport or robot connection."""
import argparse
from functools import lru_cache
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'sources'
POLICY = SRC / 'policy.onnx'
REV = 'aebe93a7db39ecfec01af40ba269b8456b733d94'
POLICY_SHA256 = '92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d'
NAMES = [f'{leg}_{joint}_joint' for leg in ('fl','fr','hl','hr') for joint in ('hipx','hipy','knee','wheel')]
TO_POLICY = np.array([0,1,2,4,5,6,8,9,10,12,13,14,3,7,11,15])
TO_ROBOT = np.argsort(TO_POLICY)
DEFAULT = np.array([.05,-.35,.65,0, -.05,-.35,.65,0, .05,.35,-.65,0, -.05,.35,-.65,0], np.float32)
SCALE = np.tile(np.array([.125,.25,.25,5.0], np.float32), 4)
KP, KD = np.tile([80.,80.,80.,0.],4), np.tile([2.,2.,2.,.8],4)
DDS_GAIN = np.array([1.5,.5,.6], np.float32)
DT = .001
DECIMATION = 20  # 1 kHz physics, 200 Hz state, 50 Hz policy
HZ = 50

def runtime_version():
    if os.environ.get('S10_RUNTIME')=='sdk':
        from s10.sdk_ort import VERSION
        return VERSION
    return ort.__version__

def policy_session(path):
    if os.environ.get('S10_RUNTIME')=='sdk':
        from s10.sdk_ort import Session
        onnx.checker.check_model(str(path), full_check=True)
        return Session(path)
    # Each worker runs many independent scenarios with the same two
    # stateless graphs. Do not use an inherited runtime across a fork.
    path=Path(path).absolute()
    stat=path.stat()
    return _python_session(path,os.getpid(),stat.st_dev,stat.st_ino,stat.st_size,
                           stat.st_mtime_ns,stat.st_ctime_ns)

@lru_cache(maxsize=4)
def _python_session(path,pid,device,inode,size,modified,changed):
    onnx.checker.check_model(str(path), full_check=True)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session = ort.InferenceSession(str(path), cfg, providers=['CPUExecutionProvider'])
    specs = [(p.name, p.shape, p.type) for p in session.get_inputs()+session.get_outputs()]
    if specs != [('obs',[1,57],'tensor(float)'), ('actions',[1,16],'tensor(float)')]:
        raise ValueError(f'Unexpected SDK model interface {specs}')
    return session

def load_model(scene='flat', wheel_shape='cylinder'):
    file = 'S10.xml' if scene == 'flat' else 'S10_track.xml'
    if wheel_shape=='cylinder':
        model = mj.MjModel.from_xml_path(str(SRC/'mjcf'/file))
    elif wheel_shape in ('capsule','sphere') and scene=='flat':
        import xml.etree.ElementTree as et
        xml=et.parse(SRC/'mjcf'/file)
        xml.find('compiler').set('meshdir',str((SRC/'meshes').resolve()))
        changed=0
        for body in xml.findall('.//body'):
            if not body.get('name','').endswith('_wheel'):continue
            geom=body.find("geom[@class='collision']")
            assert geom.get('type')=='cylinder'
            geom.set('type',wheel_shape)
            if wheel_shape=='sphere':geom.set('size','.081')
            changed+=1
        assert changed==4
        model=mj.MjModel.from_xml_string(et.tostring(xml.getroot(),encoding='unicode'))
    else:
        raise ValueError((scene,wheel_shape))
    model.opt.timestep = DT
    # The official track adds a free scene body after the robot's joint state.
    expected = (23,22,16) if scene=='flat' else (30,28,16)
    if (model.nq,model.nv,model.nu) != expected:
        raise ValueError('Unexpected S10 dimensions')
    for i, name in enumerate(NAMES):
        if (model.joint(i+1).name != name or model.actuator(i).name != name or
            model.actuator_trnid[i,0] != i+1 or model.jnt_qposadr[i+1] != i+7 or
            model.jnt_dofadr[i+1] != i+6):
            raise ValueError(f'Unexpected S10 joint mapping for {name}')
    if list(model.sensor_dim[:3]) != [4,3,3] or model.sensor(0).name != 'base_quat':
        raise ValueError('Unexpected IMU layout')
    return model

def initial_state(model, scene):
    d = mj.MjData(model)
    d.qpos[:3] = [0, -2.5 if scene=='track' else 0, .43]
    d.qpos[3:7] = [1,0,0,0]
    d.qpos[7:23] = DEFAULT
    mj.mj_forward(model, d)
    return d

def observation(d, cmd, prev):
    obs = np.empty((1,57), dtype=np.float32)
    r = np.empty(9)
    # Match the simulator's post-step sensor publication. qpos/qvel carry
    # integrated state and sensordata carries the preceding sensor sample.
    mj.mju_quat2Mat(r, d.sensordata[:4])
    obs[0,:3] = .25*d.sensordata[7:10]
    obs[0,3:6] = -r[6:9]
    obs[0,6:9] = cmd
    obs[0,9:25] = d.qpos[7:23][TO_POLICY] - DEFAULT[TO_POLICY]
    obs[0,21:25] = 0  # wheel angle is not observed
    obs[0,25:41] = d.qvel[6:22][TO_POLICY]*.05
    obs[0,41:] = prev
    return obs

def setpoints(action, n):
    ratio = min(1., n/150.)
    target = DEFAULT + SCALE * (action[TO_ROBOT]*ratio)
    vel = np.zeros(16)
    vel[3::4] = target[3::4]
    target[3::4] = 0
    return target, vel, KP*(.2+.8*ratio), KD*(1.5 if n<150 else 1.)

def pose(q):
    w,x,y,z = q[3:7]
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    tilt = math.acos(max(-1,min(1,1-2*(x*x+y*y))))
    return q[0],q[1],q[2],yaw,tilt

def displacement(samples):
    """Planar path in body axes and net motion in the starting frame."""
    yaw = np.unwrap(samples[:,3])
    mid = (yaw[:-1] + yaw[1:])/2
    dx,dy = np.diff(samples[:,:2], axis=0).T
    body = np.column_stack((np.cos(mid)*dx+np.sin(mid)*dy,
                            -np.sin(mid)*dx+np.cos(mid)*dy, np.diff(yaw)))
    x,y = samples[-1,:2]-samples[0,:2]
    c,s = np.cos(yaw[0]), np.sin(yaw[0])
    net = [c*x+s*y, -s*x+c*y, yaw[-1]-yaw[0]]
    return body, net

def trial(model, session, scene, cmd, seconds=10, settle=5, monitor=None):
    d = initial_state(model,scene)
    prev = np.zeros(16,np.float32)
    zero = np.zeros(3,np.float32)
    warm, ticks = settle*HZ, seconds*HZ
    states = np.empty((ticks+1,5))
    forces = np.empty((ticks*DECIMATION,16))
    speeds = np.empty((ticks+1,16))
    observations = np.empty((ticks,57),np.float32)
    actions = np.empty((ticks,16),np.float32)
    q, dq = d.qpos[7:23], d.qvel[6:22]
    for n in range(warm + ticks):
        k = n-warm
        obs = observation(d, zero if n<warm else cmd, prev)
        prev = session.run(['actions'],{'obs':obs})[0][0]
        if not np.isfinite(prev).all():
            raise FloatingPointError('Nonfinite ONNX output')
        qdes, vdes, kp, kd = setpoints(prev,n)
        if k>=0:
            states[k] = pose(d.qpos)
            speeds[k] = dq
            observations[k],actions[k] = obs[0],prev
        for i in range(DECIMATION):
            d.ctrl[:] = kp*(qdes-q) + kd*(vdes-dq)
            if monitor is not None and k>=0:
                monitor.before(d)
            mj.mj_step(model,d)
            if k>=0:
                forces[k*DECIMATION+i] = d.qfrc_actuator[6:22]
                if monitor is not None:
                    monitor.after(k*DECIMATION+i,d)
    states[-1],speeds[-1] = pose(d.qpos), dq
    if (abs(d.time - (seconds+settle))>1e-6 or np.any(d.warning.number)
            or not all(np.isfinite(a).all() for a in (states, forces, speeds))):
        raise RuntimeError('Invalid simulation state or MuJoCo warning')
    body,net = displacement(states)
    steady = 2*HZ
    rms = np.sqrt((forces**2).mean(axis=0))
    row = dict(policy_command=cmd.tolist(), dds_input=(cmd/DDS_GAIN).tolist(),
               net_start_frame=net, mean_body=(body.sum(axis=0)/seconds).tolist(),
               steady_mean_body=(body[steady:].sum(axis=0)/(seconds-2)).tolist(),
               min_height=float(states[:,2].min()), max_tilt_deg=float(np.degrees(states[:,4].max())),
               torque_rms_per_joint=rms.tolist(), torque_rms=float(np.sqrt((forces**2).mean())),
               torque_max_abs=float(np.max(abs(forces))),
               leg_speed_delta_rms=float(np.sqrt((np.diff(speeds[:,TO_POLICY[:12]],axis=0)**2).mean())))
    trace = dict(states=states, obs=observations, actions=actions, joint_speed=speeds,
                 body_increments=body, joint_torque=forces)
    return row,trace

def cases(extended):
    yield 'idle', np.zeros(3,np.float32)
    for axis,vec in zip(('x','y','yaw'), np.eye(3,dtype=np.float32)):
        yield 'physical_'+axis, vec*.05
    if extended:
        for axis,vec in zip(('x','y','yaw'), np.eye(3,dtype=np.float32)):
            yield 'dds_'+axis, vec*.05*DDS_GAIN
            yield 'negative_'+axis, -vec*.05
            yield 'control_'+axis, vec*.30

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policy', type=Path, default=POLICY)
    ap.add_argument('--scene', choices=('flat','track'), default='flat')
    ap.add_argument('--seconds', type=int, default=10)
    ap.add_argument('--settle', type=int, default=5)
    ap.add_argument('--extended', action='store_true')
    ap.add_argument('--trace', action='store_true')
    ap.add_argument('--out',type=Path, required=True)
    args = ap.parse_args()
    if args.seconds<3 or args.settle<3:
        ap.error('Need at least 3 s each for settling and testing')
    digest = hashlib.sha256(args.policy.read_bytes()).hexdigest()
    if args.policy.resolve()==POLICY and digest != POLICY_SHA256:
        raise ValueError('Unexpected official policy digest')
    model = load_model(args.scene)
    session = policy_session(args.policy)
    meta = dict(rev=REV, policy_sha256=digest, scene=args.scene, physics_dt=DT,
                policy_hz=HZ, settle_s=args.settle, command_s=args.seconds, joint_order=NAMES,
                runtime=os.environ.get('S10_RUNTIME','python'),
                versions=dict(mujoco=mj.__version__,onnxruntime=runtime_version(),numpy=np.__version__))
    rows = {}
    args.out.mkdir(parents=True,exist_ok=True)
    print(json.dumps(meta),flush=True)
    print('name                 mean vx        vy       yaw    tilt_max     z_min      rms_torque',flush=True)
    for name,cmd in cases(args.extended):
        row, trace = trial(model,session,args.scene,cmd,args.seconds,args.settle)
        rows[name]=row
        row['mean_body_minus_idle']=(np.array(row['mean_body'])-rows['idle']['mean_body']).tolist()
        print(f"{name:<19}",' '.join(f'{v:9.5f}' for v in row['mean_body']),
              f"{row['max_tilt_deg']:9.2f} {row['min_height']:9.3f} {row['torque_rms']:12.3f}",flush=True)
        if args.trace:
            np.savez_compressed(args.out/(name+'.npz'),**trace)
    with (args.out/'summary.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['case','cmd_x','cmd_y','cmd_yaw','net_x_m','net_y_m','net_yaw_rad',
                         'body_vx','body_vy','body_wz','steady_vx','steady_vy','steady_wz',
                         'delta_vx','delta_vy','delta_wz','z_min_m','tilt_max_deg','rms_torque_Nm'])
        for name,r in rows.items():
            writer.writerow([name,*r['policy_command'],*r['net_start_frame'],*r['mean_body'],
                             *r['steady_mean_body'],*r['mean_body_minus_idle'],r['min_height'],
                             r['max_tilt_deg'],r['torque_rms']])
    (args.out/'summary.json').write_text(json.dumps(dict(meta=meta,cases=rows),indent=2,allow_nan=False)+'\n')
if __name__ == '__main__':
    main()
