"""Reduce initialization costs for local system identification with no rendering.

Only for the unmodified flat S10 MJCF and its wheel-shape variants. Retain
geom order, explicit inertias, contacts and all sensors. Never replace the
source MJCF. Published evaluation continues to load the original meshes.
"""
import argparse,copy,hashlib,json,time
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import baseline as b

P=Path('experiments')
SOURCE=b.SRC/'mjcf'/'S10.xml'
ORIGINAL=b.load_model
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@lru_cache(maxsize=3)
def template(wheel_shape):
    if wheel_shape not in ('cylinder','capsule','sphere'):raise ValueError(wheel_shape)
    root=ET.parse(SOURCE).getroot()
    render=root.find(".//default[@class='visual']/geom")
    if render.get('contype')!='0' or render.get('conaffinity')!='0':raise ValueError('active')
    markers=[]
    for body in root.findall('.//body'):
        for g in body.findall('geom'):
            if g.get('type')!='mesh':continue
            if (g.get('class')!='visual' or set(g.attrib)!={'class','mesh','type'}or
                body.find('inertial')is None):raise ValueError(g.attrib)
            markers.append(g.attrib.pop('mesh'))
            g.set('type','sphere');g.set('size','.001');g.set('density','0')
    group=root.find('asset')
    assets=group.findall('mesh')
    if len(markers)!=17 or sorted(markers)!=sorted(g.get('name')for g in assets):raise ValueError(markers)
    for g in assets:group.remove(g)
    k=0
    for body in root.findall('.//body'):
        if body.get('name','').endswith('_wheel'):
            g=body.find("geom[@class='collision']")
            if g.get('type')!='cylinder':raise ValueError('wheel')
            g.set('type',wheel_shape)
            if wheel_shape=='sphere':g.set('size','.081')
            k+=1
    if k!=4:raise ValueError('wheel count')
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    m.opt.timestep=b.DT
    if (m.nq,m.nv,m.nu,m.nmesh)!=(23,22,16,0):raise ValueError('layout')
    return m

def training_model(scene='flat',wheel_shape='cylinder'):
    if scene!='flat':raise ValueError('flat MJCF only')
    return copy.copy(template(wheel_shape))

def check(wheel):
    t=time.monotonic();a=ORIGINAL(wheel_shape=wheel);ta=time.monotonic()-t
    t=time.monotonic();m=training_model(wheel_shape=wheel);tm=time.monotonic()-t
    assert m.ngeom==a.ngeom and m.nbody==a.nbody and a.nmesh==17
    fields=['body_pos','body_quat','body_ipos','body_iquat','body_mass','body_inertia',
        'body_geomadr','body_geomnum','body_invweight0','body_gravcomp','body_subtreemass',
        'geom_bodyid','geom_group','geom_contype','geom_conaffinity','geom_condim','geom_solimp',
        'geom_solref','geom_friction','geom_priority','geom_gap','geom_margin','geom_solmix',
        'qpos0','qpos_spring','dof_armature','dof_damping','dof_frictionloss','dof_invweight0',
        'dof_M0','actuator_trnid','actuator_ctrlrange','actuator_gear','actuator_forcerange',
        'jnt_range','jnt_pos','jnt_axis','jnt_type','sensor_dim','sensor_adr','sensor_type',
        'site_pos','site_quat','site_bodyid','site_type']
    for f in fields:np.testing.assert_array_equal(getattr(a,f),getattr(m,f),err_msg=f)
    active=(a.geom_contype!=0)|(a.geom_conaffinity!=0)
    assert np.all(~active[a.geom_type==mj.mjtGeom.mjGEOM_MESH])
    for name in ['geom_type','geom_pos','geom_quat','geom_size','geom_rbound','geom_aabb','geom_dataid']:
        np.testing.assert_array_equal(getattr(a,name)[active],getattr(m,name)[active],err_msg=name)
    pa=b.initial_state(a,'flat');pm=b.initial_state(m,'flat')
    policy=b.policy_session(b.POLICY)
    prev=np.zeros(16,'f')
    for j in range(500):
        for field in ['qpos','qvel','qacc','sensordata','actuator_force','qfrc_constraint','qacc_warmstart']:
            np.testing.assert_array_equal(getattr(pa,field),getattr(pm,field),err_msg=f'{j} {field}')
        cmd=np.array([[0.,0.,0.],[0.,.05,0.],[0.,0.,.05],[.35,.0,.06],[.42,-.06,0.]][max(0,(j-150)//70)],'f')
        x=b.observation(pa,cmd,prev)
        act=policy.run(None,{'obs':x})[0][0]
        qdes,vdes,kp,kd=b.setpoints(act,j)
        # Equal inputs throughout a deterministic motion, including
        # contact rearrangements between different wheel shapes.
        for _ in range(20):
            for model,state in ((a,pa),(m,pm)):
                state.ctrl[:]=kp*(qdes-state.qpos[7:23])+kd*(vdes-state.qvel[6:22])
                mj.mj_step(model,state)
        prev=act
    assert not pa.warning.number.any()and not pm.warning.number.any()and pa.qpos[2]>.27
    np.testing.assert_array_equal(pa.qpos,pm.qpos)
    result=dict(wheel=wheel,fields=len(fields),steps=10000,bytes=[int(a.nbuffer),int(m.nbuffer)],
        seconds=[ta,tm],contacts=int(active.sum()))
    print(result,flush=True)
    return result

def main(a):
    meta=dict(script=sha(Path(__file__)),xml=sha(SOURCE),baseline=sha(Path('baseline.py')),version=mj.__version__,
              tests=[check(k)for k in ['cylinder','sphere','capsule']])
    f=P/'stagec83'/a.name;f.mkdir(parents=True,exist_ok=False)
    with (f/'model.json').open('x')as r:json.dump(meta,r,allow_nan=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    main(p.parse_args())
