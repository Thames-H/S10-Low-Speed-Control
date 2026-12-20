"""Closed-loop development stress on standing starts with uncertain servo settings.

The fixed screening set is used for an exact low-actor vs released-ONNX
check. Draw separate blocks for training and reserve the existing check
split for final, frozen comparisons only. Save complete sensor/action pairs
for offline analysis. A fall makes a trial fail even if it later recovers.
"""
from pathlib import Path
import argparse,time,multiprocessing as mp
import numpy as np,torch
from .trial356 import draw
from .fit991 import template
from .sweepa44 import engine_for
from .seed640 import link,P,sha,save,read
from .support936 import score_watch
from s10.validate import observe_noise,summarize,Domain,Starts
from s10.control import KEYS

def scenario(c,n):
    dom=Domain(**c['domain'])
    sim=Starts([dom],settle=c['settle']).batch([0],1)
    normal=dom.floor_orientation()[1]if dom.incline_x_deg or dom.incline_y_deg else None
    noise=observe_noise(n,1.,c['seed'])*np.float32(dom.sensor)
    return sim,normal,noise

def runner(scene,params,goal,n,net=None,alter=None):
    sim,normal,noise=scene
    sim.reset();sim.obs[0,7]=goal
    h=np.empty((n,48),'f');obs=np.empty((n,57),'f');act=np.empty((n,16),'f')
    if net is None:net=link.engine
    par=params[None]
    for i in range(n):
        x=sim.obs+noise[i]
        obs[i]=x[0]
        y=net.run(None,{'obs':x,'par':par})[0]
        if alter is not None:y=alter(x,y)
        act[i]=y[0]
        h[i]=sim.step(y)[0]
        if normal is not None:h[i,3]=normal@sim.ds[0].qpos[:3]
    if not (np.isfinite(h).all()and np.isfinite(obs).all()and np.isfinite(act).all()):raise ValueError('unstable')
    return h,obs,act

def analyze(record,goal):
    h,obs,act=record
    u=summarize(h,(0.,goal,0.))
    y=h[:,1].astype('d')
    s=np.r_[0.,y.cumsum()]
    v=(s[10:]-s[:-10])*.1
    tilt=np.hypot(*h[:,4:6].T)
    w=score_watch(act)
    rl=np.maximum.accumulate(s)-s
    r=dict(fall=int(u['fall']),y=u['axis_response'],one=u['min_signed_rolling_sec'],
        when=u['rolling_start_tick'],weak=float(v.min()),at=int(v.argmin()),back=int((y<0).sum()),
        dist=float(-np.minimum(y,0.).sum()*.02),retreat=float(rl.max()*.02),
        dx=u['max_deviation_m'],yaw=float(np.rad2deg(u['max_abs_yaw_rad'])),gy=u['rms_gyro_xy'],
        dv=u['leg_delta_rms'],sd=u['osc'][1],motors=u['joint_rms'],rms=u['torque_rms'],
        peak=u['torque_peak'],tilt=float(np.rad2deg(np.arcsin(min(1.,tilt.max())))),
        watch=float(w.mean()),wmax=float(w.max()),first=u['early'][1],warning=int(u['solver_warning']))
    return r,u

def initialize(engine,settings,db):
    global opt,bank
    opt=settings;bank=db
    torch.set_num_threads(1)
    link.initialize(engine,{})

def task(job):
    c,folder=job
    name=c['label'];n=opt.ticks
    world=scenario(c,n)
    items=[]
    for label,params in bank.items():
        data=runner(world,params,opt.command,n)
        h,x,y=data
        r,u=analyze(data,opt.command)
        if not items:reference=y
        if opt.screen and opt.compare and label=='991c:18':
            src=P/'stage424/screen996b/trials'/(name+'.json')
            stored=read(src)['s996bf']
            for k,val in stored.items():
                if isinstance(val,str):
                    if val!=u[k]:raise ValueError(k)
                else:np.testing.assert_array_equal(val,u[k],err_msg=name+' '+k)
        changed=np.flatnonzero((reference!=y).any(1))
        items.append(dict(label=label,name=name,seed=c['seed'],shape=c['domain']['wheel_shape'],
                 changes=len(changed),first_change=int(changed[0]) if len(changed) else -1,**r))
        if opt.trace:
            dest=folder/f"{c['seed']}-{name}-{label}.npz"
            np.savez_compressed(dest,h=h,obs=x,act=y)
    return items

def main(a):
    tic=time.monotonic()
    torch.set_num_threads(1)
    eng=engine_for(a)
    data={};base={}
    for key in a.select:
        data[key],base[key]=template(key)
    where=P/'stage709'/a.name
    where.mkdir(parents=True,exist_ok=False)
    if a.screen:
        trials=read(P/'stage356/screen.json')['trials']
    else:trials=draw(a.seed,a.blocks,20)
    if a.kinds:trials=[t for t in trials if t['kind'] in a.kinds]
    if a.scenes:trials=[t for t in trials if t['label'] in a.scenes]
    if a.compare and (not a.screen or a.ticks!=1000 or a.command!=.05 or '991c:18'not in data):
        raise ValueError('comparison requires full stored screening conditions')
    if not trials or len(data)!=len(a.select):raise ValueError('trials')
    save(where/'plan.json',dict(params=vars(a),source=base,engine=sha(eng/'model.so'),
             script=sha(Path(__file__)),trials=trials,domain=sha(P/'trial356.py')))
    todo=[(t,where)for t in trials];rows=[]
    with mp.get_context('fork').Pool(a.workers,initializer=initialize,initargs=(eng,a,data))as pool:
        for i,b in enumerate(pool.imap_unordered(task,todo)):
            rows.extend(b)
            if not i%4 or i+1==len(todo)or any(q['fall']for q in b):
                print(i+1,len(todo),b[0]['name'],[round(x['one']*1.e3,2)for x in b],
                   [x['fall']for x in b],round(time.monotonic()-tic,1),flush=True)
    save(where/'results.json',sorted(rows,key=lambda x:(x['seed'],x['name'],x['label'])))
    for label in data:
        s=[x for x in rows if x['label']==label]
        print(label,len(s),'fallen',sum(x['fall']for x in s),'nonpositive 1s',sum(x['one']<=0 for x in s),
              'min1',round(min(x['one']for x in s),5),'sd',round(np.mean([x['sd']for x in s]),5),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name')
    p.add_argument('--native',default='a44a');p.add_argument('--verified',default='a44d')
    p.add_argument('--audit',default='a44g')
    p.add_argument('--command',type=float,default=.05);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--ticks',type=int,default=340);p.add_argument('--blocks',type=int,default=32)
    p.add_argument('--seed',type=int,default=817031)
    p.add_argument('--screen',action='store_true');p.add_argument('--compare',action='store_true')
    p.add_argument('--select',nargs='+',required=True);p.add_argument('--trace',action='store_true')
    p.add_argument('--kinds',nargs='+');p.add_argument('--scenes',nargs='+')
    main(p.parse_args())
