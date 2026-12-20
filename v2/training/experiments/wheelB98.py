"""Evaluate wheel compensation for a slow turn.

The same 57 observations must work in the SDK after getting up, and on
a held standing pose at several inclinations. Torque is checked at all
joints. Clipped one-step proportional and derivative effects are screened
before interaction with the gait and yaw feedback is optimized.
"""
from .trainB84 import *
from .trainB93 import merit
from scipy.stats import qmc

def controls(a):
    ref=read(P/'stageb82'/(a.src+'.json'))
    assert ref['keys']==list(KEYS)
    pool=[np.array(c['values'],'f') for c in ref['options'][:3]]
    origin=[(a.src,i) for i in range(3)]
    for item in a.parents:
        tag,j=item.split(':')
        if tag==a.src:q=ref['options'][int(j)]
        else:q=read(ROOT/tag/f'choice-{int(j):03d}.json')
        pool.append(np.array(q['values'],'f'));origin.append((tag,int(j)))
    parents=list(range(3,len(pool)))
    def modified(p,d):
        q=pool[p].copy()
        for k,v in d.items():
            i=KEYS.index(k);q[i]=np.clip(float(v),*CONFIG[k][:2])
        if any(np.array_equal(q,pr)for pr in pool):return
        pool.append(q);origin.append((p,d))
    def get(p,k):return float(pool[p][KEYS.index(k)])


    for p in parents:
        for gain in (-.18,0.,.16,.32,.48,.66):
            for track in (-.24,-.12,0.,.12):
                modified(p,dict(follow_wheel=gain,follow_rate=track))
        for memory in (-.12,-.26,-.42,.22):
            for delta in (.08,-.1):
                modified(p,dict(fr_memory=memory,fr_h_delta=delta,fr_k_delta=delta))
        for fr in (-.13,.0,.22):
            for h in (.4,.95):
                modified(p,dict(follow_wheel=fr,x_center=h))
    limits=dict(follow_wheel=(-.3,.53),follow_rate=(-.31,.149),fr_memory=(-.4,.25),
       fr_h_delta=(-.18,.15),fr_k_delta=(-.18,.15),fr_h_speed=(-.127,.17),fr_k_speed=(-.127,.17),
       fr_h_force=(-.0041,.0041),fr_k_force=(-.0051,.0051),fr_turn=(-.32,.27),
       fr_roll=(-.37,.38),fr_pitch=(-.29,.31),x_center=(.21,1.))
    lhs=qmc.LatinHypercube(len(limits),seed=a.seed)
    lo,hi=np.array(list(limits.values())).T
    for i,q in enumerate(lhs.random(a.n)):
        p=parents[i%len(parents)]
        opts=dict(zip(limits,lo+q*(hi-lo)))
        if i%4==1:opts.update(fr_turn=0.,fr_h_speed=0.,fr_k_speed=0.,fr_h_force=0.,fr_k_force=0.)
        if i%4==2:opts.update(fr_roll=0.,fr_pitch=0.,fr_h_delta=0.,fr_k_delta=0.,x_center=get(p,'x_center'))
        if i%4==3:opts.update(follow_wheel=get(p,'follow_wheel'),follow_rate=get(p,'follow_rate'))
        modified(p,opts)
    return np.stack(pool),origin

def init(design,worlds,ticks):
    rig.init(design,[])
    env.sims={k:env.world(c,ticks) for k,c in worlds.items()}

def trial(job):
    i,j,k,p,n=job
    if k.startswith('stand'):return i,j,env.simulate(k,p,n)
    return one(job)

def records(pool,bank,labels,n):
    jobs=[(i,j,key,p,n) for j,key in enumerate(labels) for i,p in enumerate(bank)]
    h=np.empty((len(bank),len(labels),n,28),float)
    for i,j,z in pool.imap_unordered(trial,jobs):h[i,j]=z
    if not np.isfinite(h).all():raise ValueError('invalid rollout')
    return h

def rank(h,labels,a):
    score,q=merit(h,labels,a)
    normal=np.array([k in ('0','4','6','8')for k in labels])
    stands=np.array([k.startswith('stand')for k in labels])
    t=env.forward(h[:,:,:,2]*1.e3,10)
    pos=lambda a:np.maximum(a,0.)
    weak=t.min(2)
    up=lambda x,d:pos(x-x[1]-d)
    loads=np.sqrt(h[:,:,:,12:28].mean(2))
    w=loads[:,:,[3,7,11,15]]
    q['wheel_cost']=w.mean(2)
    q['max_wheel']=w.max(2)
    over=up(loads,.06).sum(2)*78.+up(w,.005).sum(2)*581.
    torque=1025.*q['fr']+1470.*pos(q['fr']-.113)+12.*q['hr']+385.*q['max_wheel']+over
    score+=np.mean(5.5*pos(8.-weak)+24.*pos(2.-weak).clip(max=3),1)
    score+=1.9*pos(9.-weak.min(1))+6.*pos(10.-weak[:,normal].min(1))
    score+=a.effort*(.55*torque.mean(1)+.35*torque[:,stands].mean(1)+.3*torque[:,normal].mean(1))
    score+=2.1*pos(33.-env.forward(h[:,:,:,2]*1.e3,50).min(2)).mean(1)
    return score,q

def main(a):
    torch.set_num_threads(1)
    dest=ROOT/a.name;dest.mkdir(parents=True,exist_ok=False)
    tic=time.monotonic();engine=env.calibrated()
    design=plans(a.seed,a.ticks)
    bank,origin=controls(a)
    worlds={'stand':None}
    for c in env.draw(a.seed+307,2,20):worlds['stand_'+c['label']]=c
    first=['0','8','12','16','v5','stand',*list(worlds)[2:4],list(worlds)[-1]]
    second=['0','4','8','9','10','11','12','13','14','15','16','17','18','v2','v3','v5','v6','v14','v19',*worlds]
    save(dest/'plan.json',dict(settings=vars(a),source=sha(SOURCE),code=sha(Path(__file__)),parent=sha(P/'stageb82'/(a.src+'.json')),loss=sha(Path(__file__).with_name('trainB93.py')),
        evaluator=sha(Path(__file__).with_name('trainB84.py')),first=first,second=second,engine=engine,design=design,worlds=worlds,
        prior={k:sha(ROOT/k.split(':')[0]/f"choice-{int(k.split(':')[1]):03d}.json")for k in a.parents if not k.startswith(a.src+':')}))
    print('bank',len(bank),flush=True)
    with mp.get_context('fork').Pool(a.workers,initializer=init,initargs=(design,worlds,a.ticks))as pool:
        group=[];scores=[]
        for block in range(2,len(bank),a.block):
            ids=[0,1]+list(range(block,min(block+a.block,len(bank))))
            h=records(pool,bank[ids],first,min(a.ticks,a.screen))
            loss,x=rank(h,first,a)
            for j,i in enumerate(ids):
                if block>2 and j<2:continue
                r=describe(x,first,j)
                group.append(dict(index=i,edit=origin[i],metrics=r,values=bank[i].tolist(),merit=float(loss[j])))
                scores.append([loss[j],-r['weakest'],-r['min1'],r['fr']+loss[j]*.000038,(r['wheel_cost']+loss[j]*.000042)])
            k=np.argmin(np.asarray(scores)[:,0]);s=group[k]['metrics']
            print(len(group),len(bank),k,'loss,weakest,1s,nom,leg',*np.round([group[k]['merit'],s['weakest']*1.e3,
              s['min1']*1.e3,s['nominal_weak']*1.e3,s['nominal_dv']*1.e3],3),round(time.monotonic()-tic,1),flush=True)
        save(dest/'initial.json',group)
        chosen=list(range(len(a.parents)+3))
        for j,n in enumerate([14,3,3,6,6]):
            for k in np.argsort(np.asarray(scores)[:,j])[:n]:
                if int(k)not in chosen:chosen.append(int(k))
        h=records(pool,bank[chosen],second,a.ticks)
        loss,x=rank(h,second,a)
        print('finalists',len(chosen),flush=True)
        proposals=[]
        for j in np.argsort(loss):
            k=chosen[j];r=describe(x,second,j)
            entry=dict(gen=k,kind=0,merit=float(loss[j]),metrics=r,edit=origin[k],values=bank[k].tolist())
            proposals.append(entry)
            print(k,round(float(loss[j]),1),r['pos'],r['n1'],len(second),*np.round([r[t]*1.e3 for t in
                ['weakest','min1','nominal_weak','nominal_one','nominal_dv','nominal_center']],2),flush=True)
            save(dest/f'choice-{k:03d}.json',entry)
        np.savez_compressed(dest/'sample.npz',ids=chosen,h=h)
        save(dest/'proposals.json',proposals)
        print('done',round(time.monotonic()-tic,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--src',default='b82f');p.add_argument('--parents',nargs='+',default=['b82f:11','b82f:3','b93a:48'])
    for k,v in dict(seed=293877,ticks=560,screen=285,workers=8,block=24,n=110,track=.86,gait=1.,heat=1.1,center=.95,effort=1.27).items():
        p.add_argument('--'+k,type=type(v),default=v)
    main(p.parse_args())
