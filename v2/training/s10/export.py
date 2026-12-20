"""Produce the single-input SDK ONNX and verify parity on saved trajectories."""
from pathlib import Path
import argparse,hashlib,json
import torch,numpy as np
import onnx
from baseline import POLICY,policy_session,POLICY_SHA256
from .control import MotionPolicy,KEYS,param_table

def export(net,out):
    net.eval()
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    example=torch.zeros((1,57),dtype=torch.float32)
    example[0,5]=-1.
    example[0,7]=.05
    with torch.no_grad():
        torch.onnx.export(net,(example,),str(out),input_names=['obs'],output_names=['actions'],
                        opset_version=18,dynamo=False,do_constant_folding=True)
    onnx.checker.check_model(str(out),full_check=True)
    session=policy_session(out)
    original=policy_session(POLICY)
    arrays=[np.load(p)['obs'][::20] for p in sorted(Path('results/official-flat').glob('*.npz'))]
    rng=np.random.default_rng(351)
    synthetic=rng.normal(0,.2,(1024,57)).astype('f')
    synthetic[:,5]=-1.
    synthetic[:512,3:5]*=.1
    synthetic[:512,6:9]*=.15
    synthetic[512:768,6:9]=0.
    x=np.concatenate(arrays+[synthetic])
    x=np.ascontiguousarray(x)
    with torch.no_grad():
        y=net(torch.from_numpy(x)).numpy()
    z=np.concatenate([session.run(None,{'obs':o[None]})[0] for o in x])
    idle=np.linalg.norm(x[:,6:9],axis=1)==0
    if hasattr(net,'holding'):
        # The stop following a low-speed stance intentionally holds pose.
        # Compare factory-idle trajectory samples separately from arbitrary
        # synthetic inputs that may indicate a low-speed step just ended.
        idle[-len(synthetic):]=False
    large=np.linalg.norm(x[:,6:9],axis=1)>=.19
    orig=np.concatenate([original.run(None,{'obs':o[None]})[0] for o in x[idle|large]])
    err=float(np.max(np.abs(y-z)))
    same=np.array_equal(z[idle|large],orig)
    print('ONNX runtime vs Torch max',err,'bitwise factory parity',same,'max',np.max(abs(z[idle|large]-orig)),flush=True)
    if not np.isfinite(z).all() or err>.003 or not same:
        raise RuntimeError('export validation failed')
    record=dict(policy_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),original_sha256=POLICY_SHA256,
                sdk_interface=[57,16],opset=18,samples=len(x),factory_exact_count=int((idle|large).sum()),max_torch_error=err,
                parameters={k:dict(zip(KEYS,row.tolist())) for k,row in zip(('forward','lateral','turn'),net.params)})
    record['transition']=hasattr(net,'holding')
    record['adaptive']=net.low.adaptive
    if record['transition']:
        from .control import LEG_GRID
        record['leg_grid']=int(LEG_GRID)
        if hasattr(net,'slow_lateral'):
            record['slow_lateral']=dict(zip(KEYS,net.slow_lateral[0].tolist()))
        record['profile']=net.profile
        record['holding']=dict(zip(KEYS,net.holding[0].tolist()))
        if net.recovery is not None:
            record['recovery']=net.recovery.specification()
    out.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Saved',out,record['policy_sha256'])
    return session

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--params',type=Path)
    ap.add_argument('--prior',default='models/prior/inverse7.pt')
    ap.add_argument('--adaptive',action='store_true')
    ap.add_argument('--transition',action='store_true')
    ap.add_argument('--profile',choices=['legacy','positive','smooth'])
    args=ap.parse_args()
    params=param_table()[2:]
    if args.params:
        table=json.loads(args.params.read_text())['parameters']
        for i,axis in enumerate(('forward','lateral','turn')):
            for key,val in table[axis].items():
                params[i,KEYS.index(key)]=val
    if args.transition:
        from .transition import TransitionPolicy
        rest=json.loads(args.params.read_text()).get('holding') if args.params else None
        saved=json.loads(args.params.read_text()).get('profile','legacy') if args.params else 'legacy'
        recovery=json.loads(args.params.read_text()).get('recovery') if args.params else None
        slow=None
        row=json.loads(args.params.read_text()).get('slow_lateral') if args.params else None
        if row is not None:
            if set(row)!=set(KEYS):raise ValueError('incompatible slow lateral row')
            slow=torch.tensor([[row[k]for k in KEYS]],dtype=torch.float32)
        net=TransitionPolicy(params,args.prior,rest,args.profile or saved,recovery=recovery,slow=slow)
    else:
        net=MotionPolicy(params,args.prior,args.adaptive)
    export(net,args.out)
if __name__=='__main__':
    main()
