"""Audit the second simulator's logs and replay sampled GPU actions in CPU ONNX.

Only NumPy and the CPU replay dependencies are needed. Physics is not
rerun here. Test that the supplied model produces the recorded actions
on real PhysX states and verify the summary against the saved raw log.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import baseline as b

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(folder,policy,rank):
    summary=folder/f'validation-{rank}.json'
    traces=folder/f'traces-{rank}.npz'
    observed=folder/f'actions-{rank}.npz'
    d=json.loads(summary.read_text())
    if d['rank']!=rank or d['hashes'].get(policy.stem)!=digest(policy):raise ValueError('wrong PhysX model')
    if list(d['robot_joint_order'])!=[b.NAMES[i] for i in b.TO_POLICY]:raise ValueError('joint order')
    with np.load(traces,allow_pickle=False) as f:
        h=f['data']
        names=f['policies'].tolist()
        cases=f['cases'].tolist()
        origin=f['anchor']
    nt=d['seconds']*50
    if cases[:4]!=['idle','x','y','yaw'] or names!=list(d['cases']):raise ValueError('unexpected trace')
    if h.shape!=(nt,len(names),d['variations'],len(cases),30):raise ValueError('incomplete PhysX history')
    if 'controller' in d:
        ctrl=d['controller']
        if ctrl['backend']!='onnxruntime_cpu' or not ctrl['includes_settle']:
            raise ValueError('unexpected controller')
        expected=nt+50*d['hold']
        if ctrl['steps']!=expected:raise ValueError('incomplete control run')
        for name in names:
            check=ctrl['torch_check'][name]
            if check['frames']!=expected*d['variations']*len(cases):
                raise ValueError('incorrect number of action checks')
            if not 0<=check['rms']<=check['max_abs']+1.e-10:
                raise ValueError('invalid action difference')
    if not (np.isfinite(origin).all() and np.isfinite(h).all()):raise ValueError('nonfinite PhysX history')
    result=dict(contact=d['contact'],source_sha256={p.name:digest(p) for p in (summary,traces,observed)},replay={})
    with np.load(observed,allow_pickle=False) as f:
        if names!=f['policies'].tolist() or cases!=f['cases'].tolist():raise ValueError('inconsistent action logs')
        nominal=f['nominal'].reshape(nt,len(names),len(cases),73)
        sampled=f['sampled'].reshape(nt//10,len(names),d['variations']-1,3,73)
        if 'slot_origins' in f:
            shape=(len(names),d['variations'],len(cases))
            start=f['first_input'].reshape(*shape,57)
            np.testing.assert_array_equal(start[:,0],nominal[0,:,:,:57])
            np.testing.assert_array_equal(start[:,1:,1:4],sampled[0,:,:,:,:57])
            bias=f['encoder_bias'].reshape(*shape,16)
            # Each physical perturbation must be shared across controllers,
            # including every command in that block.
            np.testing.assert_array_equal(bias,np.broadcast_to(bias[0:1,:,0:1],bias.shape))
            np.testing.assert_array_equal(bias[:,0],0.)
            np.testing.assert_array_equal(bias[:,:,:,12:],0.)
            if not np.isfinite(start).all():raise ValueError('nonfinite first input')
    for name,path in [('official',b.POLICY),(policy.stem,policy)]:
        j=names.index(name)
        for i,key in enumerate(cases):
            row=h[:,j,:,i]
            desc=d['cases'][name][key]
            np.testing.assert_allclose(row[:,:,:3].mean(0,dtype='d'),desc['body'],atol=1e-7)
            np.testing.assert_allclose(row[:,:,10:26].mean(0,dtype='d')**.5,desc['rms'],atol=1e-7)
            np.testing.assert_allclose(row[:,:,5].min(0),desc['min_z'],atol=1e-6)
            np.testing.assert_allclose(np.degrees(row[:,:,6].max(0)),desc['max_tilt_deg'],atol=1e-5)
            np.testing.assert_allclose(nominal[:,j,i,6:9],np.tile(desc['cmd'],(nt,1)),atol=1e-7)
            start=origin[j,:,i]
            travel=row[:,:,3:5]-start[None,:,:2]
            np.testing.assert_allclose(np.linalg.norm(travel,axis=2).max(0),desc['excursion'],atol=1e-6)
            local=(travel[-1,:,0]+1j*travel[-1,:,1])*np.exp(-1j*start[:,3])
            net=np.column_stack([local.real,local.imag,np.mean(row[:,:,2],0,dtype='d')*d['seconds']])
            np.testing.assert_allclose(net,desc['net_start_frame'],atol=1e-6)
        np.testing.assert_array_equal(nominal[1:,j,:,41:57],nominal[:-1,j,:,57:])
        samples=np.vstack((nominal[:,j].reshape(-1,73),sampled[:,j].reshape(-1,73)))
        if not np.isfinite(samples).all():raise ValueError('nonfinite observations')
        sess=b.policy_session(path)
        predicted=np.vstack([sess.run(None,{'obs':x[None,:57]})[0] for x in samples])
        delta=np.abs(predicted-samples[:,57:])
        if 'controller' in d and d['controller']['version']==b.runtime_version():
            np.testing.assert_allclose(predicted,samples[:,57:],rtol=0.,atol=1.e-6)
        if not np.isfinite(delta).all() or delta.max()>.003:raise ValueError(('unexpected numerical mismatch',name,delta.max()))
        physical=delta*b.SCALE[b.TO_POLICY]
        result['replay'][name]=dict(sha256=digest(path),frames=len(samples),nominal_frames=nt*len(cases),
              max_abs=float(delta.max()),rms=float(np.sqrt(np.mean(delta.astype('d')**2))),
              maximum_joint_angle_rad=float(physical[:,:12].max()),
              maximum_wheel_speed_rad_s=float(physical[:,12:].max()))
    return result

def paired_slots(first,repeat,policy,rank,rows):
    """Compute load differences using only pairs at the same world coordinates."""
    def info(folder):
        return json.loads((folder/f'validation-{rank}.json').read_text())
    a,b2=info(first),info(repeat)
    for key in ('rank','contact','dt','variations','hashes','hold','seconds','seed','friction',
                'iterations','aligned','total_mass','floor','robot_joint_order','gain_mass_factors'):
        if a[key]!=b2[key]:raise ValueError('unmatched scene '+key)
    names=['official',policy.stem]
    if a['swapped_slots'] or not b2['swapped_slots'] or list(a['cases'])!=names or list(b2['cases'])!=names[::-1]:
        raise ValueError('expected original and reversed controller blocks')
    if not a.get('controller') or a['controller']['version']!=b2['controller']['version']:
        raise ValueError('use the same ONNX runtime in both tests')
    def arrays(key,*fields):
        with (np.load(first/f'{key}-{rank}.npz',allow_pickle=False) as f,
              np.load(repeat/f'{key}-{rank}.npz',allow_pickle=False) as g):
            np.testing.assert_array_equal(f['policies'],g['policies'][::-1])
            np.testing.assert_array_equal(f['cases'],g['cases'])
            return [(f[x],g[x]) for x in fields]
    (p,q),(e,h),(u,v)=arrays('actions','slot_origins','encoder_bias','first_input')
    np.testing.assert_array_equal(p,q)
    np.testing.assert_array_equal(e,h)
    np.testing.assert_array_equal(u[:,6:9],v[:,6:9])
    count=a['variations']
    cases=list(a['cases']['official'])
    p=p.reshape(2,count,len(cases),3)
    if len(np.unique(q,axis=0))!=len(q):raise ValueError('duplicate world coordinates')
    ((c1,c2),)=arrays('traces','anchor')
    delta0=c1-c2
    out=dict(contact=a['contact'],variations=count,seconds=a['seconds'],
             max_start_offset_m=float(np.linalg.norm(delta0[...,:3],axis=-1).max()),
             max_start_yaw_rad=float(np.abs(np.arctan2(np.sin(delta0[...,3]),np.cos(delta0[...,3]))).max()),
             max_input_difference=float(np.abs(u-v).max()),axes={})
    order=[a['robot_joint_order'].index(j) for j in b.NAMES]
    for i,key in enumerate(('x','y','yaw')):
        speed=[];rise=[];good=[]
        for block,(of,cf) in enumerate(((a,b2),(b2,a))):
            ref,new=of['cases']['official'][key],cf['cases'][policy.stem][key]
            np.testing.assert_array_equal(ref['cmd'],new['cmd'])
            vo,vc=[np.asarray(t['body'])[:,i] for t in (ref,new)]
            r,s=[np.asarray(t['rms'])[:,order] for t in (ref,new)]
            change=s-r
            ok=(vc>0)&(np.asarray(new['net_start_frame'])[:,i]>0)&(np.asarray(new['min_z'])>.26)&(np.asarray(new['max_tilt_deg'])<40.)
            speed.append(vc);rise.append(change);good.append(ok)
            for j in range(count):
                k=int(change[j].argmax())
                x,y=p[block,j,cases.index(key),:2]
                rows.append(dict(contact=a['contact'],axis=key,block=block,variation=j,world_x_m=float(x),
                    world_y_m=float(y),official_speed=float(vo[j]),candidate_speed=float(vc[j]),direction=int(ok[j]),
                    worst_joint=b.NAMES[k],max_rise_Nm=float(change[j,k]),**{name+'_delta_Nm':float(z)
                    for name,z in zip(b.NAMES,change[j])}))
        inc=np.array(rise)
        idx=int(inc[:,0].max(0).argmax())
        out['axes'][key]=dict(n=2*count,correct=int(np.sum(good)),nominal=[float(z[0]) for z in speed],
                max_speed_change=float(np.abs(speed[1]-speed[0]).max()),
                nominal_worst_joint=b.NAMES[idx],nominal_worst_rise=float(inc[:,0].max()),
                rms_max_diff=float(np.abs(inc[0]-inc[1]).max()),
                worst_rise=float(inc.max()))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path('results/final-physx'))
    p.add_argument('--policy',type=Path,default=Path('models/s10_low_speed.onnx'))
    args=p.parse_args()
    data=dict(version=b.runtime_version(),checks=[verify(args.folder,args.policy,i) for i in (0,1)])
    (args.folder/'replay.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for record in data['checks']:print(record['contact'],record['replay'])
if __name__=='__main__':main()
