"""Compare forward handovers on identical low-speed starts with CPU ONNX.

At fixed high positive command the full policy reduces to the factory actor
and the marked-state recovery. Export this subgraph separately for each
candidate. Check exact state and action equality against full SDK replays
using --proof. Training uses s10.walkout, not the ONNX sweep below.
"""
import argparse
from pathlib import Path
import io
import json
import hashlib
import multiprocessing as mp
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
import baseline as b
from .batch import Batch
from .control import LEG_GRID,official_net
from .handover import Recovery
from .transfer_sim import starts
from .protocol import PHASES

class Forward(nn.Module):
    def __init__(self,params):
        super().__init__()
        self.base=official_net()
        self.recovery=Recovery(params)
    def forward(self,obs):
        base=self.base(obs)
        use,act=self.recovery(obs,base,base)
        return torch.where(use,act,base)

def runtime(params):
    output=io.BytesIO()
    x=torch.zeros((1,57))
    x[0,5]=-1.;x[0,6]=.85
    torch.onnx.export(Forward(params).eval(),(x,),output,input_names=['obs'],output_names=['actions'],
                      opset_version=18,dynamo=False,do_constant_folding=True)
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(output.getvalue(),cfg,providers=['CPUExecutionProvider'])

def replay(session,stock,init,items,kind,height,edge,speed,proof,tick_count=350,*,impact=False):
    n=len(items)
    sim=Batch(init,list(range(n)),1)
    sim.obs[:,6:9]=[speed,0.,0.]
    states=np.empty((tick_count+1,n,len(sim.ds[0].qpos)))
    states[0]=[d.qpos for d in sim.ds]
    h=np.empty((tick_count,n,48),'f')
    commands=np.empty((tick_count,n,16),'f')
    marker=np.zeros((tick_count,n),bool)
    if impact:
        from .impact import windows
        boxes=np.empty((tick_count,n,20,4),'f')
    for t in range(tick_count):
        stride=sim.obs[:,41:53]*LEG_GRID
        frac=stride-np.floor(stride)
        marker[t]=(frac==0.).all(1)|(frac==.5).all(1)|((frac==.25)|(frac==.75)).all(1)
        for j,o in enumerate(sim.obs):
            model=session if marker[t,j] else stock
            commands[t,j]=model.run(None,{'obs':o[None]})[0][0]
        h[t]=sim.step(commands[t],boxes=boxes[t] if impact else None)
        states[t+1]=[d.qpos for d in sim.ds]
    if not np.isfinite(h).all() or np.any(h[:,:,46]):
        raise RuntimeError('Bad solver state')
    # Match the end and height criteria of s10.protocol. The start has
    # already been replayed, so the maxima refer to the approach segment.
    level=states[:,:,2]
    tilt=np.rad2deg(np.arccos(np.clip(1.-2.*np.sum(states[:,:,4:6]**2,2),-1.,1.)))
    upright=(tilt.max(0)<45.)&(level.min(0)>.235)
    goal=edge+.48+(.96 if kind=='stairs' else 0.)
    top=height*{'step':1,'stairs':4,'beam':0}[kind]
    clear=upright&(states[-50:,:,0].min(0)>=goal)&(np.abs(states[:,:,1]).max(0)<2.5)
    clear&=level[-50:].min(0)>top+.25
    z=h[:67]
    heading=z[:,:,2].cumsum(0)*.02
    mid=heading-z[:,:,2]*.01
    y=((z[:,:,0]*np.sin(mid)+z[:,:,1]*np.cos(mid))*.02).cumsum(0)
    output=[]
    for j,(axis,ticks) in enumerate(items):
        if proof:
            name='sidestep' if axis==1 else 'afterturn'
            trial=f'{name}_{ticks//50}s_{kind}_{round(height*1000):03}mm'
            if ticks in PHASES:
                prefix='y' if axis==1 else 'yaw'
                trial=f'timing_{prefix}_{ticks:03}t_{kind}_075mm'
            with np.load(proof/(trial+'-candidate.npz')) as doc:
                np.testing.assert_array_equal(doc['qpos'][ticks:],states[:,j])
                np.testing.assert_array_equal(doc['actions'][ticks:],commands[:,j])
        # Position before first possible front wheel contact. These
        # measurements are used only for post-run comparison.
        at=np.flatnonzero(states[:,j,0]>=edge-.39)
        approach=int(at[0]) if len(at) else len(states)-1
        q=states[approach,j]
        width=q[7:23:4]*np.array([1.,-1.,1.,-1.])
        take=slice(max(0,approach-8),max(1,approach))
        output.append(dict(axis=axis,ticks=ticks,kind=kind,height=height,clear=bool(clear[j]),
             upright=bool(upright[j]),last=float(states[-1,j,0]),switch_ticks=int(marker[:,j].sum()),
             x_margin=float(states[-50:,j,0].min()-goal),
             lane_margin=float(2.5-np.abs(states[:,j,1]).max()),
             z_margin=float(level[-50:,j].min()-top-.25),
             contact_hips=width.tolist(),contact_z=float(q[2]),contact_yaw=float(b.pose(q)[3]),
             contact_v=h[take,j,:3].mean(0).tolist(),contact_time=approach/50.,
             full_peak=float(h[:,j,10].max()),full_gyro=float(np.sqrt((h[:,j,6:8]**2).sum(1).mean())),
             first_gyro=float(np.sqrt((h[:50,j,6:8]**2).sum(1).mean())),
             first_delta=float(np.sqrt((h[:50,j,9]**2).mean())),
             first_rms=float(np.sqrt(h[:50,j,12:28].mean(dtype=float))),
             first_peak=float(h[:50,j,10].max()),
             first_power=float(h[:50,j,11].mean(dtype=float)),
             full_power=float(h[:,j,11].mean(dtype=float)),
             full_rms=np.sqrt(h[:,j,12:28].mean(0,dtype=float)).tolist(),
             peak_tilt_deg=float(tilt[:,j].max()),torque=float(np.sqrt(h[:,j,12:28].mean())),
             leg_delta=float(np.sqrt((h[:,j,9]**2).mean())),heading=float(heading[-1,j]),
             max_heading=float(np.abs(heading[:,j]).max()),lateral=float(np.abs(y[:,j]).max()),
             tilt=float(tilt[:68,j].max()),peak=float(z[:,j,10].max()),
             rms=float(np.sqrt(z[:,j,12:28].mean())),
             dv=float(np.sqrt((z[:,j,9]**2).mean())),
             gyro=float(np.sqrt((z[:,j,6:8]**2).sum(1).mean()))))
        if impact:
            output[-1]['impact']=windows(h[:,j],boxes[:,j],0)
    return output

# Share starts via fork to keep the contact states and prior actions exact.
STARTS=[]

def check(item):
    index,params,proof=item
    session=runtime(params)
    stock=b.policy_session(b.POLICY)
    results=[]
    for group in STARTS:
        results.extend(replay(session,stock,*group,proof))
    scores=summarize(results)
    return dict(index=index,params=params,**scores,results=results)

def summarize(records):
    standard=[r for r in records if r['ticks'] in (100,250)]
    ok=sum(r['clear'] for r in records)
    main=sum(r['clear'] for r in standard)
    failed=sum(not r['upright'] for r in records)
    peaks={k:max(abs(r[k]) for r in records) for k in (
        'max_heading','lateral','tilt','peak','rms','dv','gyro','heading','switch_ticks')}
    loss=1.9*(len(records)-ok)+4.*(len(standard)-main)+180.*failed
    loss+=peaks['max_heading']*53.+peaks['lateral']*21.+peaks['peak']*.6
    loss+=peaks['rms']+peaks['dv']*22.+peaks['gyro']*24.+peaks['tilt']*1.25
    for k in ('full_peak','torque','full_gyro','leg_delta','peak_tilt_deg'):
        if all(k in r for r in records):peaks[k]=max(r[k]for r in records)
    if 'full_peak' in peaks:
        loss+=.36*max(0.,peaks['full_peak']-33.)+.35*max(0.,peaks['peak_tilt_deg']-20.)
        loss+=2.3*max(0.,peaks['torque']-6.)+6.*max(0.,peaks['leg_delta']-.72)
    return dict(loss=loss,passed=ok,total=len(records),main=main,count=len(standard),
                failed=failed,peaks=peaks)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--indexes',type=int,nargs='+')
    p.add_argument('--ticks',type=int,nargs='+',default=[100,250])
    p.add_argument('--kinds',nargs='+',choices=['stairs','step','beam'],default=['stairs','step','beam'])
    p.add_argument('--height',type=float,default=.075)
    p.add_argument('--edge',type=float,default=1.4)
    p.add_argument('--speed',type=float,default=.85)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--proof',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.speed<.19 or min(a.ticks)<1 or a.workers<1:p.error('Use a forward command with valid starts')
    source=json.loads(a.bank.read_text())
    bank=source['options'] if 'options' in source else [source['recovery']]
    ids=a.indexes or list(range(len(bank)))
    if a.proof and (len(ids)!=1 or not set(a.ticks)<={100,250,*PHASES} or
                    set(a.ticks).intersection(PHASES) and a.height!=.075):
        p.error('Supply one index and matching transfer or timing trials for proof')
    STARTS.clear()
    for kind in a.kinds:
        init,items=starts(a.policy,a.ticks,kind,a.height,a.edge)
        STARTS.append((init,items,kind,a.height,a.edge,a.speed))
    jobs=[(i,bank[i],a.proof) for i in ids]
    if a.workers==1 or len(jobs)==1:rows=[check(task)for task in jobs]
    else:
        with mp.get_context('fork').Pool(a.workers) as pool:
            rows=pool.map(check,jobs)
    rows.sort(key=lambda v:v['loss'])
    details=dict(policy_sha256=hashlib.sha256(a.policy.read_bytes()).hexdigest(),
        bank_sha256=hashlib.sha256(a.bank.read_bytes()).hexdigest(),height=a.height,edge=a.edge,
        speed=a.speed,chronology='from switch to 7 s after switch',proof=bool(a.proof),rows=rows)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(details,allow_nan=False)+'\n')
    for r in rows[:5]:
        cols=['heading','max_heading','lateral','peak','dv','gyro']
        print(r['index'],r['passed'],'/',r['total'],'main',r['main'],'/',r['count'],
              'falls',r['failed'],np.round([r['peaks'][k]for k in cols],4))

if __name__=='__main__':main()
