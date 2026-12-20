"""World path and signed progress computed independently of SDK replay metrics."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import csv,hashlib

def report(p,seconds=60):
    with np.load(p,allow_pickle=False) as z:
        a=z['poses'][:seconds*50+1]
        q=z['torque'][:seconds*50].astype('d')
    eps=np.unwrap(a[:,3]);yaw=eps-eps[0]
    world=(a[:,0]+1j*a[:,1])
    u=(world-world[0])*np.exp(-1j*eps[0])
    v=np.diff(world)*50*np.exp(-.5j*(eps[1:]+eps[:-1]))
    vy=v.imag
    x=np.r_[0,vy.cumsum()]*.02
    w=np.diff(eps)*50
    def win(n):return (x[n:]-x[:-n])*(50./n)
    def rms(v):return np.sqrt((v*v).mean())
    a=np.vstack([np.zeros((1,16)),np.cumsum((q*q).mean(1),axis=0)])
    d=np.sqrt(a[-1]/len(q));e=np.sqrt((a[250:]-a[:-250])/250.)
    return dict(velocity=vy.mean(),y=u[-1].imag,x=u[-1].real,
          drift=abs(u.real).max(),yaw_end=np.rad2deg(yaw[-1]),
          yaw=np.rad2deg(abs(yaw).max()),yaw_early=np.rad2deg(abs(yaw[:131]).max()),
          yaw_late=np.rad2deg(abs(yaw[250:]).max()),yaw_rate=rms(w),yaw_rate_late=rms(w[250:]),
          vx=rms(v.real),ripple=vy[150:].std(),ripple200=win(10)[150:].std(),
          back=(vy<0.).mean(),retreat_mm=np.maximum(-vy,0.).sum()*20,
          lag1=win(50).min(),lag02=win(10).min(),lag02steady=win(10)[150:].min(),
          first1=x[50],peak=np.abs(q).max(),rms=rms(q)),d,e

def table(tags,seconds,conditions):
    for label in conditions:
        for t in (0,4,8):
            for name in tags:
                base=Path('experiments/stage302/extended')/(name+'-'+str(seconds)+'-'+str(t))
                z=base/(label+'_y-candidate.npz')
                if not z.exists():continue
                src=base/(label+'_y-official.npz')
                _,d,e=report(src,seconds)
                row,m,v=report(z,seconds)
                yield dict(tag=name,delay=t,mode=label,**row,
                  delta=(m-d).max(),motor=(m-d).argmax(),
                  delta5=(v-e).max(),motor5=(v-e).max(0).argmax(),
                  file=str(z),sha256=hashlib.sha256(z.read_bytes()).hexdigest())
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--dds',action='store_true')
    p.add_argument('--output',type=Path)
    p.add_argument('--metrics',default='velocity y x drift yaw yaw_late ripple back lag1 lag02 lag02steady rms delta delta5')
    a=p.parse_args()
    rows=list(table(a.tags,a.seconds,('physical','dds') if a.dds else ('physical',)))
    print(a.metrics)
    for row in rows:
        print(row['mode'],row['delay'],row['tag'],*(round(row[k],5)for k in a.metrics.split()))
    if a.output:
        assert len(rows)==len(a.tags)*3*(1+a.dds)
        with a.output.open('x',newline='') as s:
            w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
