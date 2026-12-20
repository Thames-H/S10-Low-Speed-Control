"""Cross-check lateral patches in matched worlds without regenerating them."""
import argparse,time,json
from pathlib import Path
import torch
import numpy as np
from . import lateral411 as lat
from .lateral411 import KEYS,START,sha,read,save,csvwrite,rows,load_params,run,cost

OUT=Path('experiments/stage414')

def matrix(bank):
    if list(KEYS[:len(bank['keys'])])!=bank['keys']:raise ValueError('key layout')
    fixed=load_params(START)[1].numpy()
    values=np.tile(fixed,(len(bank['options']),1))
    for i,opt in enumerate(bank['options']):
        if opt['axis']!=1 or len(opt['values'])!=len(bank['keys']):raise ValueError('layout')
        values[i,:len(bank['keys'])]=opt['values']
    if not np.array_equal(fixed,values[0]):values=np.vstack([fixed,values])
    return values

@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(1)
    start=time.monotonic()
    bank=read(args.bank)
    values=matrix(bank)
    offset=len(values)-len(bank['options'])
    if args.only:
        ids=[0]+[j+offset for j in args.only if j+offset!=0]
    else:ids=list(range(len(values)))
    if len(set(ids))!=len(ids)or any(i<0 for i in ids):raise ValueError('indices')
    batch=values[ids]
    folder=OUT/args.name
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',dict(bank=str(args.bank),source=sha(args.bank),
        indices=[i-offset for i in ids],scenes=args.scenes,cmd=args.cmd,steps=args.steps,
        code=sha(Path(__file__)),control=sha(Path('s10/control.py')),metrics=sha(Path(lat.__file__))))
    driver=lat.make_dynamic(len(batch))
    for scene in args.scenes:
        world=lat.load_world(scene,args.steps,args.cmd)
        stats,h=run(driver,world,batch,args.workers,args.cmd,True)
        for key in ['full','heading','soft','walk']:stats[key]=cost(stats,key)
        data=rows(stats,0,scene)
        for row,i in zip(data,ids):row['slot']=i-offset
        csvwrite(folder/(scene+'.csv'),data)
        if args.trace:
            np.savez_compressed(folder/(scene+'.npz'),logs=h,reference=world[2])
        print(scene,'n',len(batch),'time',round(time.monotonic()-start,2),'best',flush=True)
        sel=[0]+list(np.argsort(stats['full'])[:3])
        for j in sel:
            print(ids[j]-offset,*[round(stats[k][j],5)for k in 'full mean minimum min02 dx yaw wave gyro dv excess max5'.split()],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bank',type=Path,required=True)
    ap.add_argument('--name',required=True)
    ap.add_argument('--scenes',nargs='+',default=['flat','seat0','seat8'])
    ap.add_argument('--steps',type=int,default=500)
    ap.add_argument('--only',type=int,nargs='+')
    ap.add_argument('--trace',action='store_true')
    ap.add_argument('--cmd',type=float,default=.05)
    ap.add_argument('--workers',type=int,default=5)
    evaluate(ap.parse_args())
