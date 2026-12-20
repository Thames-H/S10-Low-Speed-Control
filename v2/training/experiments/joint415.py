"""Combine startup and steady lateral refinements, retaining the parent row."""
from pathlib import Path
from hashlib import sha256
import csv,json,argparse
import numpy as np
from .lateral411 import KEYS,CONFIG,START,load_params,read,save,sha,csvwrite
from .eval414 import OUT
from .probe412 import S,EARLY,FEEDBACK

P=Path('experiments')
STORE=P/'stage415'
MODES=np.asarray([[1,1,1,1],[2.1,1,.7,.6],[1,1.65,1,.6],[1.,.8,2.2,.8],[.9,.9,1,1.8],
                  [1.8,.65,1.7,.83],[1.6,1.2,.55,1.35]])
def features(r,ref):
    get=lambda k:float(r[k])
    rel=lambda k:get(k)-float(ref[k])
    high=lambda k:max(0.,rel(k))
    yaw=get('yaw')*1370+get('yawrms')*880+get('yawlate')*283+abs(get('yawend'))*265
    yaw+=get('dx')*2580+get('xrms')*1117+get('vxrms')*1082+get('yawrate')*201
    track=abs(get('mean')-.05)*13800+abs(get('steady')-.05)*10914+get('gap')*870
    track+=abs(get('first')-.05)*1052+max(0.,.038-get('minimum'))*1430+get('rmse02')*842
    track+=max(0.,.004-get('min02'))*795+get('back')*93+get('wave')*1153
    soft=get('gyro')*382+get('dv')*326+get('vz')*346+get('peak')*1.33
    soft+=get('gyrolate')*206+get('tilt')*319+get('wave')*660+get('step')*700
    soft+=high('gyro')*1120+high('dv')*3038+high('wave')*903+high('peak')*2.35
    load=max(0.,get('excess'))*166+max(0.,get('max5'))*320+get('total')*68
    load+=high('excess')*1023+high('max5')*464+high('total')*94+high('effort')*219
    load+=get('effort')*14+get('power')*3.9+get('peak')*.88
    fail=(1-get('upright'))*3.e4+max(0.,.008-get('minimum'))*1.e4
    return np.array([yaw,track,soft,load])+fail

def records(folder):
    base=OUT/folder
    cfg=read(base/'plan.json')
    bank=Path(cfg['bank'])
    assert cfg['source']==sha(bank)
    rows=[]
    for name in cfg['scenes']:
        with (base/(name+'.csv')).open()as f:d=list(csv.DictReader(f))
        assert [int(r['slot'])for r in d]==cfg['indices']and len(d)>1
        rows.append(d)
    return read(bank),cfg,rows

def ranks(folder,scope='all'):
    bank,cfg,rows=records(folder)
    scores=np.array([[features(r,data[0])for r in data]for data in rows])
    if scope=='all':
        weights=np.array([2.4 if scene=='flat' else .31 if scene=='round' else 1. for scene in cfg['scenes']])
    elif scope=='nominal':weights=np.asarray([1. if scene=='flat'else 0. for scene in cfg['scenes']])
    else:weights=np.ones(len(rows))
    center=np.average(scores,axis=0,weights=weights)
    spread=((scores-scores[:,:1])*weights[:,None,None]**.5).max(0)
    combined=(center+.24*spread)@MODES.T
    slots=np.asarray(cfg['indices'])
    sorted_slots=slots[np.argsort(combined,axis=0,kind='stable')]
    best=[]
    for j in sorted_slots.flatten():
        if j>=0 and j!=slots[0]and j not in best:best.append(int(j))
    return bank,best,combined

def assign(raw,v):
    if len(v)>len(raw):raise ValueError('size')
    x=raw.copy();x[:len(v)]=v
    return x

class Pool:
    def __init__(self,base=START):
        self.base=load_params(base)[1].numpy()
        self.rows=[];self.used=set()
        self.add(load_params(START)[1].numpy(),kind='reference')
        self.add(self.base,kind='parent')
        self.lo,self.hi=np.array([CONFIG[k][:2]for k in KEYS]).T
    def add(self,values,**desc):
        x=np.array(values,dtype='f')
        if x.shape!=self.base.shape or not np.isfinite(x).all():raise ValueError('actor')
        token=sha256(x.tobytes()).hexdigest()
        if token in self.used:return
        self.used.add(token)
        self.rows.append(dict(axis=1,slot=len(self.rows),values=x.tolist(),meta=desc))
    def store(self,p,**details):
        save(p,dict(keys=KEYS,options=self.rows,reference=sha(START),code=sha(Path(__file__)),**details))
        print('bank',p,len(self.rows))

def joint(left,right,path,count,seed):
    start,best,_=ranks(left)
    end,last,_=ranks(right)
    assert start['keys']==end['keys']==list(KEYS)
    a=Pool()
    head=best[:count];tail=last[:count]
    print('entry',head,'periodic',tail,flush=True)
    jx=np.array([k in FEEDBACK for k in KEYS]);early=np.array([k in EARLY for k in KEYS])
    bound=np.asarray(a.base,dtype='d')
    rng=np.random.default_rng(seed)
    def merge(i,j,x,y,w):
        l=np.array(start['options'][i]['values'])-bound
        r=np.array(end['options'][j]['values'])-bound
        delta=x*l+y*r
        delta[jx]=w*x*l[jx]+(1-w)*y*r[jx]
        z=np.clip(bound+delta,a.lo,a.hi)
        z[delta==0]=bound[delta==0]
        a.add(z,entry=i,steady=j,x=x,y=y,mix=w)
    for i in head:
        for j in tail:merge(i,j,1.,1.,.86)
    for _ in range(count*count):
        i=rng.choice(head[:max(3,count//2)]).item();j=rng.choice(tail).item()
        merge(i,j,rng.uniform(.74,1.35),rng.uniform(.54,1.18),rng.choice([1.,.52,.18]).item())
    for i in head:a.add(start['options'][i]['values'],entry=i)
    for i in tail:a.add(end['options'][i]['values'],steady=i)
    a.store(path,left=left,right=right,seed=seed)

def report(folder,n):
    bank,cfg,rows=records(folder)
    best=ranks(folder)[1]
    print(folder,'best',best[:12])
    keys='mean minimum min02 dx yaw yawrms wave gyro dv excess max5'
    print(keys)
    for i in [cfg['indices'][0]]+best[:n]:
        for col in rows:
            data=col[cfg['indices'].index(i)]
            print(i,data['scene'],*[round(float(data[k]),5)for k in keys.split()])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--join',nargs=2)
    ap.add_argument('--report',nargs='+')
    ap.add_argument('--count',default=11,type=int)
    ap.add_argument('--best',default=2,type=int)
    ap.add_argument('--seed',type=int,default=571783)
    ap.add_argument('--name',default='together')
    args=ap.parse_args()
    if args.join:joint(*args.join,STORE/(args.name+'.json'),args.count,args.seed)
    for folder in args.report or []:report(folder,args.best)
