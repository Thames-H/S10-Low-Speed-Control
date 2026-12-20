"""Recompute the isolated physical and unscaled DDS comparisons from SDK traces.

The archived poses are at 50 Hz and motor efforts at 1 kHz. Both
policies must start identically after standing. Zero input from rest is
an explicit control, distinct from release following a marked maneuver.
"""
import argparse,hashlib,json,csv,io
from pathlib import Path
import numpy as np
import baseline as b

AXES=('x','y','yaw')
ROOT=Path('experiments/stage302/extended')
def sha(src):return hashlib.sha256(src.read_bytes()).hexdigest()
def same(x,y):np.testing.assert_allclose(x,y,rtol=2e-10,atol=2e-11)
def store(path,data,verify):
    if verify or path.exists():assert path.read_bytes()==data,path
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb')as f:f.write(data)

def read(src,summary,axis,scale,ticks):
    with np.load(src,allow_pickle=False)as f:
        assert set(f.files)=={'poses','commands','torque','warmup'}
        p,m,u,w=[f[k]for k in ('poses','commands','torque','warmup')]
    assert all(np.isfinite(v).all()for v in (p,m,u,w))
    assert p.shape==(ticks+1,5)and m.shape==(ticks,5,16)
    assert w.shape==(451,5)and u.shape==(ticks,20,16)
    assert hashlib.sha256(w.tobytes()).hexdigest()==summary['warmup_sha256']
    same(summary['input_scales'],scale);same(summary['command'],scale*b.DDS_GAIN)
    same(summary['after_stand'],w[200]);same(summary['start'],w[-1]);same(w[-1],p[0])
    y=np.unwrap(p[:,3]);a=(y[1:]+y[:-1])*.5
    z=p[:,0]+1j*p[:,1];d=np.diff(z)*np.exp(-1j*a)
    body=np.column_stack([d.real,d.imag,np.diff(y)])
    net=(z[-1]-z[0])*np.exp(-1j*y[0])
    same(summary['net'],[net.real,net.imag,y[-1]-y[0]])
    same(summary['mean'],body.mean(0)*50.)
    same(summary['steady'],body[100:].mean(0)*50.)
    rms=np.sqrt(np.mean(u.reshape(-1,16)**2,axis=0))
    same(summary['joint_rms'],rms);same(summary['torque_rms'],np.sqrt(np.mean(rms*rms)))
    same(summary['peak_torque'],np.max(np.abs(u)))
    same(summary['peak_tilt_deg'],np.rad2deg(np.max(p[:,4])))
    same(summary['min_z'],np.min(p[:,2]))
    data=dict(max_center_distance_m=float(np.abs(z-z[0]).max()),
              min_z=summary['min_z'],tilt_deg=summary['peak_tilt_deg'],
              torque_rms=summary['torque_rms'],torque_peak=summary['peak_torque'],
              motor_hash=hashlib.sha256(m.tobytes()).hexdigest())
    for j,k in enumerate(AXES):
        data['mean_'+k]=summary['mean'][j]
        data['net_'+k]=summary['net'][j]
    if axis is not None:
        c=np.r_[0.,body[:,axis].cumsum()]
        v=c[50:]-c[:-50]
        data.update(target=summary['command'][axis],raw=summary['input_scales'][axis],
             mean=summary['mean'][axis],steady=summary['steady'][axis],first_s=float(c[50]),
             min_1s=float(v.min()),max_1s=float(v.max()),min_start_s=float(v.argmin()/50.),
             positive_1s=int((v>0.).sum()),windows=len(v),min_200ms=float(5.*min(c[10:]-c[:-10])))
    return data

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag',required=True)
    ap.add_argument('--seconds',type=int,default=60)
    ap.add_argument('--delays',type=int,nargs='+',default=[0,4,8])
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    assert args.seconds>=5 and len(set(args.delays))==len(args.delays)
    target=Path('models')/(args.tag+'.onnx')
    assert sha(b.POLICY)==b.POLICY_SHA256
    np.testing.assert_array_equal(b.DDS_GAIN,np.array([1.5,.5,.6],dtype='f'))
    inputs={};rows=[]
    for i,k in enumerate(AXES):
        e=np.eye(3,dtype='f')[i]*.05
        inputs['physical_'+k]=(i,e/b.DDS_GAIN)
        inputs['dds_'+k]=(i,e)
    inputs['idle']=(None,np.zeros(3,'f'))
    manifest={str(target):sha(target)}
    for delay in args.delays:
        root=ROOT/f'{args.tag}-{args.seconds}-{delay}'
        summary=root/'summary.json';doc=json.loads(summary.read_bytes())
        manifest[str(summary)]=sha(summary)
        assert doc['meta']==dict(policy_sha256=sha(target),original_sha256=b.POLICY_SHA256,
              sdk_commit=b.REV,onnxruntime='1.22.0',init='seated',scene='flat',idle=.5,
              stand_seconds=4.005,rl_hold=5,seconds=args.seconds,delay_ms=delay,joint_order=list(b.NAMES),
              stand_hz=200,policy_hz=50,physics_hz=1000)
        assert set(inputs)==set(doc['cases'])
        warm=set()
        for k,(axis,scale)in inputs.items():
            rec=doc['cases'][k]
            assert rec['same_warmup']is True
            for name in ('official','candidate'):
                src=root/(k+'-'+name+'.npz')
                manifest[str(src)]=sha(src)
                warm.add(rec[name]['warmup_sha256'])
                result=read(src,rec[name],axis,scale,args.seconds*50)
                diff=np.subtract(rec[name]['joint_rms'],rec['official']['joint_rms'])
                rows.append(dict(delay_ms=delay,case=k,actor=name,**result,
                                 worst_motor=b.NAMES[diff.argmax()],motor_delta=float(diff.max())))
            if k=='idle':
                assert rec['official']==rec['candidate']
                assert rows[-1]['motor_hash']==rows[-2]['motor_hash']
            else:
                print(delay,k,*(round(rows[-1][a],6)for a in ('mean','min_1s','min_200ms','motor_delta')))
        assert len(warm)==1
    dst=Path('experiments/stage308')/(args.tag+'-'+str(args.seconds))
    s=io.StringIO();writer=csv.DictWriter(s,list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    store(dst/'comparison.csv',s.getvalue().encode(),args.verify)
    out=dict(inputs=manifest,output=sha(dst/'comparison.csv'),rows=len(rows))
    store(dst/'inputs.json',(json.dumps(out,sort_keys=True,indent=2)+'\n').encode(),args.verify)
    print('Verified'if args.verify else 'Wrote',len(rows),'trajectories',out['output'])
if __name__=='__main__':main()
