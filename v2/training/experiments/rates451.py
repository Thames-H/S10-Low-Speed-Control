"""Rank motion by worst backward segment, path, ride quality and effort."""
import argparse
from pathlib import Path
import csv,json
import numpy as np

def data(name,required=()):
    p=Path('experiments/stage414')/name
    plan=json.loads((p/'plan.json').read_bytes())
    files=[p/(label+'.csv') for label in (required or plan['scenes'])if (p/(label+'.csv')).is_file()]
    table=[list(csv.DictReader(f.open()))for f in files]
    ids=[int(x['slot'])for x in table[0]]
    assert all(ids==[int(x['slot'])for x in rows]for rows in table)
    q={k:np.array([[float(r[k])for r in test]for test in table])for k in table[0][0]if k!='scene'}
    return np.array(ids),[f.stem for f in files],q
def parts(d,idx=1):
    def extra(k,a):return np.maximum(0.,d[k]-a)
    def bad(k):return extra(k,d[k][...,idx:idx+1])
    def missing(k,a):return np.maximum(0.,a-d[k])
    def distance(k,a):return np.abs(d[k]-a)
    motion=d['travel_back']*2.8+missing('half',.016)*1279+missing('minimum',.024)*1371
    motion+=missing('half',.0)*1218+missing('minimum',.01)*2355+d['half_gap']*2541
    motion+=d['retreat']*.139+d['rise5']*1354+missing('min02',-.027)*497
    rate=distance('mean',.05)*7907+distance('steady',.05)*4902+d['gap']*283+extra('maximum',.079)*912
    drift=d['yaw']*625+bad('yaw')*915+d['yawrms']*844+d['dx']*1524+bad('dx')*1691
    drift+=d['xrms']*1199+extra('yaw',.082)*923+distance('yawend',0.)*302
    ride=bad('gyro')*1466+bad('dv')*1698+bad('wave')*2111+bad('step_jolt')*1757+d['wave']*923
    ride+=bad('yawrsteady')*761+d['yawrsteady']*283+bad('slide')*13+bad('clear_max')*2.6+bad('force_sd')*4.2
    load=bad('effort')*456+bad('max5')*358+bad('excess')*647+bad('total')*145+bad('peak')*4.5
    load+=bad('power')*17+bad('frratio')*51+extra('excess',.018)*108
    return np.stack([motion,rate,drift,ride,load],axis=-1)
MODES=np.array([[1.5,1.,1.,1.,.81],[1.,.8,1.4,.74,.682],[1.2,.7,.8,.7,1.59],
     [1.,1.,.83,1.73,.78],[2.41,.72,.67,.63,.61],[1.,1.77,1.,1.,.8],[2.4,.76,1.84,.89,.73]])
def rank(name,n=10,anchor=1,required=()):
    ids,labels,q=data(name,required)
    w=parts(q,anchor)
    limits=1.e5*(1-q['upright']).max(0)+np.maximum(0.,.009-q['minimum'].min(0))*6418
    limits+=np.maximum(0.,-.008-q['half'].min(0))*1289+np.maximum(0.,q['travel_back'].max(0)-13.)*1.47
    total=(w.mean(0)+w.max(0)*.35)@MODES.T+limits[:,None]
    order=[]
    for j in np.argsort(total,axis=0).ravel():
        if j not in order:order.append(j)
        if len(order)>=n:break
    return q,labels,ids,order,total[:,0]
def report(a):
    q,labels,ids,order,cost=rank(a.name,a.n,a.anchor)
    print(len(labels),labels,len(ids),[int(ids[j])for j in order])
    print('slot worst half/1s/reverse/yaw/dx | mean speed,yaw,gyro,dv,wave,torque,FR,score')
    for j in list(dict.fromkeys([0,a.anchor]+order[:a.show]+[np.where(ids==j)[0][0]for j in a.slots])):
        col=lambda k:q[k][:,j]
        x=[col('half').min(),col('minimum').min(),col('travel_back').max(),col('yaw').max(),col('dx').max()]
        z=[col(k).mean()for k in ('mean','yaw','gyro','dv','wave','effort','frrms')]+[cost[j]]
        print(ids[j],*(round(v,4)for v in x),'|',*(round(v,4)for v in z))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--anchor',type=int,default=1)
    p.add_argument('--n',type=int,default=12);p.add_argument('--show',type=int,default=5)
    p.add_argument('--slots',nargs='+',type=int,default=[])
    report(p.parse_args())
