"""Ablate wheel-pair loading, corrective yaw and swing clearance under slip."""
from pathlib import Path
import argparse,numpy as np,runpy
from .joint415 import Pool,KEYS,sha,load_params,read
from .lateral411 import P
from . import surge426 as old
from . import lateral411 as lat

def run(driver,world,params,workers,cmd=.05,trace=False):
    d,h=old.run(driver,world,params,workers,cmd,True)
    y=h[:,:,1].astype('d')
    x=np.vstack((np.zeros_like(y[:1]),np.cumsum(y,axis=0)))
    w=25
    d['half']=((x[w:]-x[:-w])/w).min(0)
    d['travel_back']=((np.maximum.accumulate(x,axis=0)-x).max(0))*20.
    d['half_bad']=np.sum((x[w:]-x[:-w])<0.,axis=0)
    d['half_gap']=np.maximum(.014-(x[w:]-x[:-w])/w,0.).mean(0)
    d['yawacc']=np.sqrt((np.diff(h[:,:,2].astype('d'),axis=0)**2).mean(0))
    d['hipwarm']=(np.sqrt(h[:250,:,17].mean(0))-np.sqrt(world[2][:250,17].mean()))
    d['hubwarm']=(np.sqrt(h[:250,:,19].mean(0))-np.sqrt(world[2][:250,19].mean()))
    return (d,h)if trace else d

def generate(a):
    p=Pool()
    originals={tag:load_params(P/(tag+'.json'))[1].numpy()for tag in a.tags}
    for t,v in originals.items():p.add(v,model=t)
    rng=np.random.default_rng(a.seed);u=rng.uniform
    def add(model,**v):
        row=originals[model].copy()
        for k,x in v.items():row[KEYS.index('relief_'+k)]=x
        p.add(np.clip(row,p.lo,p.hi),parent=model,adjust=v)
    t=a.tags[0]
    for other in (0.,.76):
        for key,val in [('weight',-.12),('weight',.09),('front',.006),('rear',.007),('rear',.013),
              ('rear',-.002),('right',.006),('step',.018),('step',-.018),('yaw',-.68),('yaw',.51),
              ('spin',.006),('spin',-.006),('rate',.16),('rate',-.16),
              ('swing',.047),('swing',-.049),('diagonal',.09),('diagonal',-.09),
              ('support',-.009),('support',.009),('clear',-.006),('clear',.006),
              ('roll_rate',-.021),('roll_rate',.021)]:
            add(t,**{key:val,'other':other})
    for tilt in (0.,.67):
        for load in (-.04,-.15,-.25):
            for rear in (.0,.005,.011):
                add(t,roll=tilt,weight=load,rear=rear,front=rear*.39,diagonal=-load*.24)
    while len(p.rows)<a.n:
        i=len(p.rows);v=dict(enter=u(.015,.034),width=u(.018,.071),roll=u(0.,.74),other=u(0.,1.))
        if i%4==0:v.update(roll=0.,other=0.)
        if i%4==1:v.update(roll=0.)
        if i%5 in (0,2,3,4):
            v.update(rear=u(-.001,.011),front=u(-.001,.008),right=u(-.001,.003),
                weight=u(-.21,.1),diagonal=u(-.08,.1),swing=u(-.035,.047),support=u(-.009,.009))
        if i%5 in (1,2,3):
            v.update(yaw=u(-.89,.42),rate=u(-.15,.167),step=u(-.024,.033),
              spin=u(-.007,.007),clear=u(-.006,.006),roll_rate=u(-.014,.017))
        if i%3==0:v.update(delay=u(-.029,.047))
        add(str(rng.choice(a.tags)),**v)
    p.store(P/'stage451'/(a.name+'.json'),inputs={t:sha(P/(t+'.json'))for t in a.tags},
            script=sha(Path(__file__)),seed=a.seed)
if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--generate',action='store_true')
    a,_=p.parse_known_args()
    if a.generate:
        p.add_argument('name');p.add_argument('--n',type=int,default=144)
        p.add_argument('--tags',nargs='+',default=['s443b']);p.add_argument('--seed',type=int,default=889017)
        generate(p.parse_args())
    else:
        lat.run=run
        lat.cost=old.score
        runpy.run_module('experiments.eval414',run_name='__main__')
