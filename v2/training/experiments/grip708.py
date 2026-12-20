"""Tune load-dependent lateral support on recorded SDK timing profiles.

The training callback has no access to the case labels or simulator state.
Its 57 inputs match the deployment interface. A delayed/stale/dropped packet
runner is checked independently against complete SDK and ONNX replays.
"""
from pathlib import Path
import argparse,multiprocessing as mp,time
import numpy as np,torch
from .learn499 import good,root,sha,KEYS,save
from .fine638 import starting
from .seed640 import link,read,P
from .timed705 import Packets,suite
from .sway699 import route

def measure(x):
    p=x['pose']
    d=np.diff(p[:,0]+1j*p[:,1])*50*np.exp(-.5j*(p[1:,3]+p[:-1,3]))
    h=np.zeros((len(d),28),'f')
    h[:,0],h[:,1],h[:,2]=d.real,d.imag,50*np.diff(p[:,3])
    h[:,3]=p[1:,2]
    h[:,4:6]=x['obs'][:,[4,3]]
    h[:,6:9]=4*x['obs'][:,:3]
    v=x['speed'].astype('d')
    dv=np.diff(v,axis=0)[:,np.arange(16)%4!=3]
    h[:,9]=np.sqrt((dv**2).mean(1))
    h[:,10]=np.abs(x['tau']).max((1,2))
    h[:,11]=x['schedule'][:,1] if 'schedule' in x else 0.
    h[:,12:28]=(x['tau']**2).mean(1)
    return h

class PacketCache(dict):
    """Bound simulator state per worker, releasing C++ replay handles.

    A fit varies the command and mechanical profile between batches. An
    inactive case can be rebuilt from the same initial state. Only the
    most recent six profiles stay warm, independent of the run length.
    """
    def __init__(self,capacity=6):
        super().__init__()
        if capacity<1:raise ValueError("invalid cache capacity")
        self.capacity=capacity
    def __getitem__(self,key):
        item=self.pop(key)
        super().__setitem__(key,item)
        return item
    def __setitem__(self,key,item):
        if key in self:raise KeyError("replacing a live simulator")
        if len(self)>=self.capacity:
            old=self.pop(next(iter(self)))
            packet=old[0]if isinstance(old,tuple)else old
            packet.close()
        super().__setitem__(key,item)

def init(net,cmd,n,base,burn,seed):
    global origin,frames,target,begin,initial,scenarios
    link.initialize(net,{})
    frames=n;target=cmd;origin=PacketCache();begin=burn;initial=base
    scenarios=suite.scenarios(30,seed)

def replay(job):
    i,key,values=job
    if key not in origin:
        packet=Packets(scenarios[key],target,frames,begin)
        warm=packet.cache(initial)
        origin[key]=(packet,measure(warm))
    packet,head=origin[key]
    h=np.concatenate((head,measure(packet.run(values))))
    # Re-run the first nonzero change from rest. No optimization may
    # change prefix samples omitted by the restart.
    if i==2:
        test=Packets(scenarios[key],target,frames)
        try:
            full=measure(test.run(values))
            np.testing.assert_array_equal(h,full,err_msg='wrong restart '+key)
        finally:test.close()
    return i,key,h

def weights(a):
    p={}
    axes=dict(slide=.00326,spin=.00197,wide=.00165,roll=.00173,
              diagonal=.00158,front=.0012,heave=.00137,velocity=.0082)
    from s10.control import FINISH_KNOTS
    if a.mode=='feet':del axes['velocity']
    for axis,value in axes.items():
        for k in range(FINISH_KNOTS):
            p[f'traction_{axis}_{k:02d}']=value
    return p

def fourier_basis(a,quant):
    from s10.control import FINISH_KNOTS
    n=FINISH_KNOTS
    axes=list(dict.fromkeys(k.split('_')[1] for k in quant))
    if len(quant)!=len(axes)*n:raise ValueError('periodic controls only')
    ph=np.arange(n)*2.*np.pi/n
    allm=[];prior=[]
    for j,axis in enumerate(axes):
        for f in range(n//2+1):
            for b in range(1 if f in (0,n//2)else 2):
                v=np.zeros(len(quant))
                v[j*n:(j+1)*n]=(np.sin(ph*f) if b else np.cos(ph*f))
                allm.append(v)
                scale=dict(slide=3.41,spin=1.39,roll=1.14,diagonal=1.11,
                           wide=1.09,front=1.,heave=.97,velocity=.83)[axis]
                q=2.36 if f in (2,4,6) else 1.22 if f<7 else .91
                prior.append(scale*(.31 if f==0 else q)*min(1.,6./(f+.13)))
    return np.stack(allm),np.array(prior)

def losses(history,cut,focus,focus_penalty,ref,target):
    """Reduce backward ticks, roll and jitter while bounding motor load."""
    h=history[cut:].astype(float)
    x,y,w=[h[:,:,i] for i in range(3)]
    theta=history[:,:,2].astype(float).cumsum(0)*.02
    delta_x=.02*np.cumsum(history[:,:,0]*np.cos(theta-.01*history[:,:,2])-
          history[:,:,1]*np.sin(theta-.01*history[:,:,2]),axis=0)
    a=theta[cut:];q=delta_x[cut:]
    wx,wy=h[:,:,6],h[:,:,7]
    gy=np.hypot(wx,wy)
    dv=h[:,:,9]
    torque=np.sqrt(h[:,:,12:28].mean(0))
    c=1./np.sqrt(len(y))
    def rise(t):return good(t-t[0])
    def top(t):return abs(t).max(0)
    def roll(b,n):
        z=np.concatenate([np.zeros_like(b[:1]),b.cumsum(0)],0)
        return (z[n:]-z[:-n])/n
    def harmonic(v):
        phase=np.arange(len(v),dtype=float)*(.02*2.*np.pi*focus)
        g=phase[None,:]*np.arange(1,9)[:,None]
        pair=np.vstack([np.sin(g),np.cos(g)])
        return pair@(v-v.mean(0))*(2./len(v))
    y0=y-target
    yy=roll(y,10)
    slope=np.diff(y,axis=0)
    sd=y.std(0);speed=y.mean(0)
    low=y.min(0);peak=y.max(0);weak=yy.min(0)
    r=torque-torque[0];heat=good(r)
    load=np.sqrt((torque**2).mean(1))
    hscale=np.array([.109,.138,.175,.008]*4)
    floor=target*.32
    limit=target+.029
    back=good(-y)
    ripple=good(floor-y)
    trans=np.vstack((harmonic(y)/.0022,c*y0/.00193,c*(yy-target)/.00231,
        c*ripple/.00113,c*good(y-limit)/.00189,
        c*slope/.00231,c*good(floor+.007-yy)/.00164,
        c*back/.00089,(speed-target)/.00173))
    heading=np.vstack((c*w/.028,c*a/.014,c*q/.016,c*x/.0036,
        harmonic(x)/.0032,c*np.diff(x,axis=0)/.00341,c*roll(x,7)/.00438,
        c*good(abs(a)-.025)/.011,rise(top(theta))/.0096,
        rise(top(delta_x))/.00834,c*good(abs(q)-.021)/.011))
    motion=np.vstack((c*gy/.019,c*dv/.026,harmonic(wx)/.016,harmonic(wy)/.017,
        c*np.diff(w,axis=0)/.033,rise(root(gy))/.0054,rise(root(dv))/.0062,
        c*good(gy-.18)/.024,c*good(dv-.19)/.037))
    force=np.vstack((heat.T/hscale[:,None],rise(load)/.013,(load-load[0])/.049,
        c*good(h[:,:,10]-9.)/2.6))
    slip=root(x)*31001+root(roll(x,7))*10676+root(np.diff(x,axis=0))*7451
    slip+=top(x)*2602+root(w)*2051+rise(root(w))*4854
    slip+=root(a)*2454+root(q)*2913
    score=sd*94516+root(slope)*19607+root(yy-target)*35103
    score+=root(ripple)*85721+root(back)*71668+root(good(y-limit))*23913
    score+=good(floor-low)*4341+good(peak-limit)*4471+abs(speed-target)*89819
    score+=good(floor-weak)*15397+good(.8*target-speed)*139171
    risk=rise(root(gy))*20357+rise(root(dv))*21156+root(gy)*4824+root(dv)*6812
    risk+=rise(top(theta))*10983+rise(top(delta_x))*9761+top(a)*2471+top(q)*2093
    thermal=(heat/hscale).sum(1)*12+rise(load)*11214+(load-load[0])*3442
    violation=good(root(dv)-root(dv)[0]-.0047)*33336+good(root(gy)-root(gy)[0]-.0036)*37455
    violation+=good(top(theta)-top(theta)[0]-.0088)*10333+good(top(delta_x)-top(delta_x)[0]-.0058)*9811
    violation+=good(sd-sd[0]-.00041)*159514+good(abs(speed-target)-.00478)*91355
    score+=slip*focus_penalty+thermal+risk+violation
    report=np.stack((top(theta),peak,root(slope),top(delta_x),root(w),low,
           speed,sd,weak,root(gy),root(dv),load,heat.max(1),heat[:,3::4].max(1),
           root(y0),root(x),(y<0).mean(0),sd),1)
    return [trans*1.42,heading*1.11*focus_penalty,motion,force],score,report

def engine_for(a):
    where=P/'stage706'
    src=where/a.native
    v=read(src/(a.verified+'.json'))
    assert v['source']==sha(where/'dev.onnx')and v['runner']==sha(Path('build/native613.so'))
    assert v['compiled']==sha(src/'model.so')and v['inputs']==sha(src/'spec.json')
    assert sum(t[2]for t in v['tests']if t[0].endswith(':'+str(a.command)) or ':' not in t[0])>=9000
    p=read(src/(a.audit+'.json'))
    assert p['engine']==v['compiled'] and p['runner']==sha(link.RUNNER)
    assert p['source']==sha(P/'timed705.py')
    assert sum(q['steps']for q in p['tests'] if q['target']==a.command)>=3750
    return src

@torch.no_grad()
def main(a):
    torch.set_num_threads(1);tic=time.monotonic()
    rng=np.random.default_rng(a.seed);dest=Path('experiments/stage708')/a.name
    dest.mkdir(exist_ok=False,parents=True)
    pool,base=starting(a)
    ref={}
    if not a.reuse:raise ValueError('use a calibrated starting point')
    parent=base.copy()
    table=weights(a);indices=np.array([KEYS.index(k)for k in table])
    ranges=np.array(list(table.values()))
    on=base[KEYS.index('traction_onset')]*base[KEYS.index('entry')]*50.
    if a.burn>=on-1:raise ValueError('suffix reaches warm samples')
    if a.ticks<228 or not 0<a.burn<a.cut:raise ValueError('incorrect support')
    d=a.dims;first=2+2*d;n=first+15
    spec=dict(args={k:str(v) if isinstance(v,Path)else v for k,v in vars(a).items()},
        control=sha(Path('s10/control.py')),script=sha(Path(__file__)),columns=table)
    save(dest/'plan.json',spec)
    net=engine_for(a)
    if (a.command==.025)!=a.verified.endswith('b'):raise ValueError('target verification')
    a.focus=float(base[KEYS.index('freq')])
    if a.cut+80>a.ticks:raise ValueError('too few samples')
    print(a.name,n,'starts',a.scenes,'sec',round(time.monotonic()-tic,1),flush=True)
    basis,weight=fourier_basis(a,table)
    moves=np.zeros((15,len(table)))
    moves[:]=rng.standard_normal(moves.shape)*.0065
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(net,a.command,a.ticks,base,a.burn,a.physics))as jobs:
        for g in range(a.gens):
            amp=a.radius*(1.-.64*g/a.gens)*[.81,1.17,.42,.29,.63][g%5]
            subset=rng.choice(len(indices),d,replace=False,p=weight/weight.sum())
            rows=np.repeat(parent[None],n,axis=0)
            rows[0]=base
            delta=np.zeros((n,len(table)))
            delta[2:2+d]=basis[subset]*amp
            delta[2+d:first]=-delta[2:2+d]
            delta[first:]=moves
            rows[2:,indices]=np.clip(parent[indices].astype('d')+ranges*delta[2:],
                                        pool.lo[indices],pool.hi[indices])
            stats={s:np.empty((a.ticks,n,28),'f')for s in a.scenes}
            tasks=[(i,s,params)for i,params in enumerate(rows)for s in a.scenes]
            for i,k,h in jobs.imap_unordered(replay,tasks):stats[k][:,i]=h
            blocks=[];values=[];summary=[]
            for key in a.scenes:
                r,c,m=losses(stats[key],a.cut,a.focus,a.penalty,ref.get(key),a.command)
                blocks.append(r);values.append(c-c[0]);summary.append(m)
            val=np.stack(values);metric=np.stack(summary)
            cost=val.mean(0)+.29*val.max(0)+.07*val[0]+good(metric[:,:,1].max(0)-.113)*1700
            cost+=.12*np.sort(val,axis=0)[-min(2,len(val)):].mean(0)
            cost+=np.sum(((rows[:,indices]-base[indices])/ranges)**2,1)*a.prior
            if not np.isfinite(cost).all():raise ValueError('bad proposal')
            j=int(np.argmin(cost))
            # A rejected center can fall back to row zero.
            blocks=[np.vstack(b)/np.sqrt(len(b)) for b in zip(*blocks)]
            med=(parent[indices]-base[indices])/ranges
            candidates=route(blocks,amp,basis[subset],med)
            level=np.array([.91,.53,.39,1.12,.87,.44,.28,.64,.71,.48,.31,.98])
            if g%3==1:level=level[::-1]
            if g%3==2:level=np.roll(level,4)*1.38
            step=candidates*level[:,None]
            shift=(parent[indices]-rows[j,indices])/ranges
            moves[:12]=step+shift
            moves[-3]=-.68*shift
            moves[-2]=.31*shift
            if j==1:
                topn=2+np.argsort(cost[2:first])[:3]
                moves[-3]=delta[topn].sum(0)*.49
                moves[-2]=delta[topn[1]]*.33
            next_step=2+np.argmin(cost[2:first])
            moves[-1]=delta[next_step]*.69
            parent=rows[j].copy()
            for k in dict.fromkeys([*np.argsort(cost)[:5],np.argmin(metric[:,:,1].max(0)),np.argmin(metric[0,:,1])]):
                pool.add(rows[k],round=g,row=int(k))
            np.savez_compressed(dest/f'round-{g:03d}.npz',cost=cost,scores=val,metrics=metric,
                 values=rows[:,indices],subset=subset,winner=j)
            print(g,j,round(cost[j]-cost[0],2),'yaw',np.rad2deg(metric[:,j,0]).round(3).tolist(),
                'vx',metric[:,j,15].round(5).tolist(),'reversals',metric[:,j,-2].round(5).tolist(),'sd',metric[:,j,-1].round(6).tolist(),'hot',np.round(metric[1:,j,11:14].max(0),5).tolist(),
                'sec',round(time.monotonic()-tic,1),flush=True)
    pool.store(dest.parent/(a.name+'.json'),plan=spec)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='706a')
    p.add_argument('--verified',required=True)
    p.add_argument('--mode',default='all',choices=['all','feet'])
    p.add_argument('--command',type=float,choices=[.025,.05],default=.05)
    p.add_argument('--audit',default='706g')
    p.add_argument('--parent',default='701a:4')
    p.add_argument('--source',type=Path,default=Path('experiments/s554b.json'))
    p.add_argument('--scenes',nargs='+',default=['mix_003','mix_007','mix_023'])
    p.add_argument('--workers',type=int,default=5);p.add_argument('--ticks',type=int,default=349)
    p.add_argument('--gens',type=int,default=27);p.add_argument('--seed',type=int,default=7087712)
    p.add_argument('--physics',type=int,default=899071)
    p.add_argument('--dims',type=int,default=21)
    p.add_argument('--penalty',type=float,default=1.)
    p.add_argument('--prior',type=float,default=.169)
    p.add_argument('--radius',type=float,default=.283)
    p.add_argument('--burn',type=int,default=92)
    p.add_argument('--cut',type=int,default=132)
    p.add_argument('--reuse',action='store_true')
    main(p.parse_args())
