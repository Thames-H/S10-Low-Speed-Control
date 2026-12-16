"""Fit a load-conditioned leg inverse dynamics prior on GPUs 6 and 7."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

class Inverse(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mean',torch.tensor([.16,.65,0.,46.,0.,0.,0.,0.,0.,0.]))
        self.register_buffer('scale',torch.tensor([.145,.45,.10,46.,.9,2.8,.22,20.,65.,4.]))
        self.register_buffer('tau_scale',torch.tensor([5.,2.,4.]))
        self.net=nn.Sequential(nn.Linear(10,width),nn.SiLU(),nn.Linear(width,width),
                               nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3))
    def forward(self,x):
        return self.tau_scale*self.net((x-self.mean)/self.scale)

def load(path,device='cpu'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    model=Inverse(data['width'])
    model.load_state_dict(data['weights'])
    return model.to(device).eval().requires_grad_(False)

def train():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('experiments/inverse.npz'))
    ap.add_argument('--out',type=Path,default=Path(os.getenv('S10_RUN','experiments')))
    ap.add_argument('--batch',type=int,default=8192)
    ap.add_argument('--steps',type=int,default=24000)
    args=ap.parse_args()
    gpu=int(os.environ['S10_CARD'])
    if gpu not in (6,7) or torch.cuda.device_count()!=1:
        raise RuntimeError('Run via train67.sh on master')
    width=64 if gpu==6 else 96
    seed=20261212+gpu
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('highest')
    device='cuda:0'
    print(gpu,os.environ['CUDA_VISIBLE_DEVICES'],torch.cuda.get_device_properties(device),flush=True)
    data=np.load(args.data)
    x,y=[torch.as_tensor(data[k],device=device) for k in ('x','y')]
    n=len(x)*15//16//4*4
    xt,yt=x[n:],y[n:]
    net=Inverse(width).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.00001,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=args.steps,pct_start=.06,
                                                  div_factor=10.,final_div_factor=100.,cycle_momentum=False)
    start=time.monotonic()
    best=1e9
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(physical_gpu=gpu,uuid=os.environ['CUDA_VISIBLE_DEVICES'],width=width,
                seed=seed,train=n,validation=len(xt),updates=args.steps,batch=args.batch,
                data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest())
    print(report)
    for step in range(1,args.steps+1):
        idx=torch.randint(n,(args.batch,),device=device)
        error=(net(x[idx])-y[idx])/net.tau_scale
        loss=error.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step%1000==0 or step in (1,args.steps):
            with torch.no_grad():
                e=net(xt)-yt
                rmse=e.square().mean(0).sqrt()
                score=rmse.mean().item()
                print(step,'holdout RMSE (Nm)',*[round(el,6) for el in rmse.tolist()],
                      'max abs',round(e.abs().max().item(),6),'seconds',round(time.monotonic()-start,2))
                if score<best:
                    best=score
                    report.update(best_step=step,rmse=rmse.tolist(),max_abs=e.abs().max().item())
                    torch.save(dict(weights=net.state_dict(),width=width,step=step),
                               args.out/f'inverse{gpu}.pt')
    report['elapsed']=time.monotonic()-start
    report['peak_bytes']=torch.cuda.max_memory_allocated()
    (args.out/f'inverse{gpu}.json').write_text(json.dumps(report,indent=2)+'\n')
    print('DONE',report)
    if best>.02: raise RuntimeError('Inverse dynamics validation error too large')
if __name__=='__main__':
    train()
