"""Test recovery parameters on development trials near the clearance boundary.

Precompute each low-speed ONNX start once. Selection depends only on previous
development results. Neither the scenario nor the timing enters the controller.
"""
import argparse
import json
import hashlib
import multiprocessing as mp
from pathlib import Path
import numpy as np
import baseline as b
from .batch import Domain
from .protocol import Trial
from .roll_eval import snapshot, restore
from .transfer_sim import starts
from .walk_eval import replay, runtime

TASKS=[]
AXES=('x','y','yaw')

def choose(doc,axis,count,phase_samples=0,include=(),*,corridor=False):
    rows=[]
    requested=set(include)
    extra=[]
    for name,r in sorted(doc['trials'].items()):
        s=Trial(**r['spec'])
        if s.terrain not in ('step','beam','stairs') or len(s.commands)!=2:continue
        low,fast=s.commands
        if (not np.array_equal(low[1:],.05*np.eye(3)[axis]) or low[0]!=s.leadin or
                fast[1]<.42 or any(fast[2:]) or fast[0]!=7.):continue
        a,c=r['official'],r['candidate']
        paired=a['clear'] or c['clear']
        if not paired and name not in requested:continue
        goal=s.start+.48+(.96 if s.terrain=='stairs' else 0.)
        # Older trials only contain the endpoint. It is used for ranking,
        # never to assign a success without the last full second.
        margin=c.get('clearance',{}).get('x_margin_m',c['end_xyz'][0]-goal-.9*fast[1])
        if corridor:
            margin=min(margin,c.get('clearance',{}).get('lane_margin_m',np.inf))
        item=(not c['clear'],float(margin),name,s,Domain(**r.get('domain',{})),a,c)
        if paired:rows.append(item)
        if name in requested:extra.append(item)
    rows.sort(key=lambda x:(not x[0],x[1],x[2]))
    n=sum(v[0] for v in rows)
    selected=rows[:n+count]
    # Supplement clearance cases with a spread of paired first-second
    # body rate changes. Fixed cases have no phases and are skipped here.
    if phase_samples:
        tail=[x for x in rows[n+count:] if x[-2]['clear'] and
              all('phases' in u for u in x[-2:])]
        tail.sort(key=lambda x:x[-1]['phases']['first']['gyro_rms']-
                               x[-2]['phases']['first']['gyro_rms'])
        if tail:
            picks=np.linspace(len(tail)-1,0,min(len(tail),phase_samples))
            selected.extend(tail[int(round(k))] for k in picks)
    existing={r[2] for r in selected}
    selected.extend(r for r in extra if r[2] not in existing)
    return selected

def prepare(job):
    policy,spec,domain,axis=job
    init,_=starts(policy,[round(spec.leadin*50)],spec.terrain,spec.height,spec.start,domain,axes=(axis,))
    return snapshot(init)

def run(job):
    index,config=job
    controller=runtime(config)
    stock=b.policy_session(b.POLICY)
    out={}
    for key,s,init,axis,ref in TASKS:
        record=replay(controller,stock,init,[(axis,round(s.leadin*50))],s.terrain,s.height,
                      s.start,s.commands[1][1],None)[0]
        if index==0 and (record['clear']!=ref['clear'] or record['upright']!=ref['upright'] or
                         abs(record['last']-ref['end_xyz'][0])>1.e-8):
            raise ValueError('Unmodified recovery changed trajectory '+key)
        out[key]={k:record[k] for k in ('clear','upright','last','first_gyro','first_delta',
                   'first_rms','first_peak','full_peak','full_gyro','torque','leg_delta','peak_tilt_deg',
                   'x_margin','lane_margin','z_margin','switch_ticks','contact_time')}
    return dict(index=index,rows=out)

def score(rows,refs,*,corridor=False):
    missed=[k for k,r in rows.items() if not r['clear']]
    lost=[k for k in missed if refs[k]['passed']]
    falls=sum(not r['upright'] for r in rows.values())
    slack=np.array([min(r['x_margin'],r['lane_margin']) if corridor else r['x_margin']
                    for k,r in rows.items() if refs[k]['passed']])
    near=np.mean(np.maximum(.15-slack,0.)**2)**.5 if slack.size else 0.
    avg={k:float(np.mean([r[k] for r in rows.values()])) for k in
         ('first_gyro','first_delta','first_rms','first_peak','full_gyro','leg_delta','torque','full_peak')}
    peak=max(r['full_peak'] for r in rows.values())
    tilt=max(r['peak_tilt_deg'] for r in rows.values())
    value=(5000*falls+250*len(lost)+12*len(missed)+110*near+
           sum(avg[k]*w for k,w in zip(avg,(21.,20.,1.,.45,16.,18.,1.,.53)))+.28*peak+.2*tilt)
    return dict(falls=falls,lost=lost,missed=missed,score=float(value),mean=avg,
                min_margin=float(slack.min()) if slack.size else None,peak=peak,tilt=tilt)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for p in ('policy','bank','out'):ap.add_argument('--'+p,type=Path,required=True)
    ap.add_argument('--summaries',nargs='+',type=Path,required=True)
    ap.add_argument('--axes',choices=AXES,nargs='+',default=['y','yaw'])
    ap.add_argument('--count',type=int,default=3,help='nearest other cases per panel and axis')
    ap.add_argument('--phase-samples',type=int,default=0,
                    help='also cover paired first-second body rates per panel and axis')
    ap.add_argument('--include',nargs='+',default=[],
                    help='explicit additional development cases, as panel_index/trial')
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--corridor',action='store_true',
                    help='Also use lateral clearance to select and rank borderline development trials')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if min(args.count,args.phase_samples)<0 or args.workers<1 or len(set(args.axes))<len(args.axes):ap.error('Invalid settings')
    if args.out.resolve() in {p.resolve() for p in
                              (args.policy,args.policy.with_suffix('.json'),args.bank,*args.summaries)}:
        ap.error('Use a different output path from all inputs')
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    digest=sha(args.policy)
    model=json.loads(args.policy.with_suffix('.json').read_text())
    if digest!=model['policy_sha256']:raise ValueError('Model hash mismatch')
    bank=json.loads(args.bank.read_text())['options']
    if not bank or model['recovery']!=bank[0]:raise ValueError('Option zero must equal current recovery')
    lookup={}
    work=[]
    for i,path in enumerate(args.summaries):
        doc=json.loads(path.read_text())
        meta=doc['meta']
        if meta['candidate_sha256']!=digest or meta['official_sha256']!=b.POLICY_SHA256:
            raise ValueError('Wrong development policy')
        for axis in args.axes:
            a=AXES.index(axis)
            include=[k.split('/',1)[1] for k in args.include if k.startswith(str(i)+'/')]
            for missed,gap,name,s,d,f,c in choose(doc,a,args.count,args.phase_samples,include,
                                                 corridor=args.corridor):
                key=str(i)+'/'+name
                lookup[key]=dict(passed=f['clear'],current=c['clear'],axis=axis,margin=gap)
                work.append((key,s,d,a,c))
    if not lookup:raise ValueError('Empty development panel')
    missing=set(args.include)-set(lookup)
    if missing:raise ValueError('Unavailable development cases '+repr(sorted(missing)))
    settings=dict(model=digest,bank=sha(args.bank),sources=[sha(p)for p in args.summaries],
                  runtime=b.runtime_version(),refs=lookup)
    if args.phase_samples:settings['phase_samples']=args.phase_samples
    if args.corridor:settings['corridor']=True
    rows=[]
    if args.out.exists():
        previous=json.loads(args.out.read_text())
        if not args.resume or previous.get('meta')!=settings:raise ValueError('Existing or different experiment')
        rows=previous['results']
    done={r['index'] for r in rows}
    if len(done)!=len(rows) or not done.issubset(range(len(bank))) or any(
            set(r['rows'])!=set(lookup) for r in rows):
        raise ValueError('Invalid partial results')
    ctx=mp.get_context('fork')
    print('cases',len(work),'parameters',len(bank),'completed',len(done),flush=True)
    with ctx.Pool(args.workers) as pool:
        snapshots=pool.map(prepare,[(args.policy,s,d,a)for _,s,d,a,_ in work],chunksize=1)
    TASKS.clear()
    for (key,s,d,a,c),(state,obs) in zip(work,snapshots):
        TASKS.append((key,s,restore(s,d,state,obs),a,c))
    def save():
        args.out.parent.mkdir(parents=True,exist_ok=True)
        temp=args.out.with_suffix('.partial')
        temp.write_text(json.dumps(dict(meta=settings,results=sorted(rows,key=lambda r:r['score'])),
                                   allow_nan=False)+'\n')
        temp.replace(args.out)
    def add(z):
        z.update(score(z['rows'],lookup,corridor=args.corridor))
        rows.append(z)
        print(z['index'],'lost',len(z['lost']),'missed',len(z['missed']),
              'score',round(z['score'],2),'peak',round(z['peak'],2),flush=True)
        if len(rows)%5==0:save()
    if 0 not in done:add(run((0,bank[0])))
    with ctx.Pool(args.workers) as pool:
        for result in pool.imap_unordered(run,[(i,p) for i,p in enumerate(bank) if i and i not in done]):
            add(result)
    save()

if __name__=='__main__':main()
