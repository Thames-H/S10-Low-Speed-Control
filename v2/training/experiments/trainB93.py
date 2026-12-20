"""Search yaw feedback on both acquisition and later steps under delay.

All training intervals are synthetic and all observations use the 57-value
policy interface. Validation of nominal torque and steady gait uses the
full SDK independently. Held out schedules are never used here.
"""
from .trainB84 import *

EXTRA={
 'loop':dict(rate=.054,ratecap=.0027,roll_d=.0081,lowpass_knee=.058,yaw_servo=.103,yaw_d=.026,
             yaw_w=.33,drive_slew=.041,drive_cap=.013,wheel_mix=.32,yaw_feedback=.12,yaw_forget=.1),
 'load':dict(angle_hr=.0067,angle_hl=.004,angle_fl=.004,angle_fr=.004,spin_support=.01,
             spin_pitch=.034,spin_tuck=.0025,spin_release=.0054,turn_extend=.0009,spin_clearance=.00055),
 'cruise':dict(coast_filter=.071,coast_onset=.083,coast_return=.22,coast_threshold=.079,coast_rate=.036,
              coast_lift=.00043,coast_swing=.024,coast_force=.022,coast_lead=.0035,coast_stroke=.047),
 'feet':dict(hip=.0031,height=.0015,pitch=.003,bias=.0013,offset=.007,lift=.00035,width=.019,
           freq=.025,turn_lift=.00038,turn_sway=.0019,lead=.0051),
 'accelerate':dict(onset_rate=.035,onset_freq=.065,intro_soft=.046,entry_steer=.51,entry_speed=.018,
             acquire_rate=.305,acquire_spin=.012,pivot_brake=.021,pivot_angle=.092,yaw_pre=.091,
             transfer_hip=.047,transfer_wheel=.12),
}
for name in ('twist','wheel','extension','steer'):
    EXTRA[name]={k:v*.35 for k,v in GROUPS[name].items()}

def merit(h,tags,a):
    b,c,n,k=h.shape
    nominal=np.array([s in ('0','4','6','8')for s in tags])
    q={k:v.reshape(b,c)for k,v in env.metrics(h.reshape(-1,1,n,k)).items()}
    x,y,w,d,yaw,m,leg,g=env.parts(h)
    pos=lambda v:np.maximum(0.,v)
    rms=lambda a:np.sqrt(np.mean(a*a,axis=2))
    z=env.forward(w*1.e3,10)
    z1=env.forward(w*1.e3,50)
    t=123
    weak=z.min(2);late=z[:,:,t:].min(2);one=z1.min(2)
    load=rms(m[:,:,t:]);warm=rms(m[:,:,:t]);eff=rms(m)
    speed=w.mean(2)*1000
    delta=(w*1000-50.).cumsum(2)*.02
    motion=(1.86*pos(12.-weak)+2.15*pos(9.-late)+3.4*pos(33.-one)+4.7*pos(21.-one)+
        6.6*pos(3.-weak).clip(max=10)+3.8*rms(pos(11.-z))+.32*rms(z-50.)+.23*rms(z1-50.)+
        .16*rms(w*1000.-50.)+1.92*abs(speed-50)+.21*abs(delta[:,:,-1])+1.4*abs(w[:,:,t:].mean(2)*1000.-50))
    motion+=nominal*(5.2*pos(10.-weak)+5.4*pos(38.-one)+3.5*pos(16.-late)+.9*pos(speed-53.))
    motion+=15.*pos(1.-weak).clip(max=2.)+pos(7.-z[:,:,:15].min(2))*2.2
    # Use the paired candidate as reference for changes across motors.
    up=lambda z,d:pos(z-z[1]-d)
    dv=rms(leg[:,:,t:])*1000;gyro=rms(g[:,:,t:])*1000
    center=q['turn']*1000.;tilt=np.rad2deg(q['tilt'])
    gait=.65*dv+.44*gyro+.12*q['dv']*1000+.0075*leg.max(2)*1.e3+2.1*tilt+.11*rms(leg[:,:,:t])*1.e3
    gait+=nominal*(1.34*pos(dv-35.)+1.13*pos(gyro-29.)+.51*up(dv,.23)+.6*up(gyro,.11)+1.9*pos(tilt-1.13))
    gait+=.52*up(dv,1.8)+.27*up(gyro,2.5)
    heat=13*q['rms']+8.*q['hr']+77.*q['fr']+9.2*up(warm,.11).sum(2)+6.3*up(eff,.05).sum(2)
    heat+=nominal*(38.*up(load,.09).sum(2)+56.*up(load[:,:,12],.03)+190.*up(load[:,:,7],.0008)
        +78.*up(eff[:,:,12],.036)+266.*up(eff[:,:,7],.001)+25*up(eff,.045).sum(2))
    heat+=10.*pos(q['peak']-10.)+1.25*up(q['peak'],.3)
    location=.54*center+1.26*pos(center-28.)+nominal*(3.15*pos(center-24.)+1.05*up(center,1.))
    value=a.track*motion+a.gait*gait+a.heat*heat+a.center*location
    value+=5.e4*((q['height']<.34)|(q['tilt']>.27)|(q['peak']>20.)|(one<=0.))
    score=.5*value.mean(1)+.13*np.quantile(value,.8,axis=1)+.15*value.max(1)+.22*value[:,nominal].mean(1)
    score+=a.track*(1.97*pos(9.-weak.min(1))+2.93*pos(24.-one.min(1))+
                     2.13*pos(6.-late.min(1))+2.15*pos(10.-weak[:,nominal].min(1)))
    q.update(leg_late=dv,gyro_late=gyro,load_hr=load[:,:,12],load_fr=load[:,:,7],steady=late,
        direction=motion,heat=heat,gait=gait,location=location)
    return score,q

def train(a):
    torch.set_num_threads(1)
    start=time.monotonic();rng=np.random.default_rng(a.seed)
    checks=env.calibrated()
    src=P/'stageb82'/(a.bank+'.json')
    data=read(src)
    assert data['keys']==list(KEYS)
    base=np.array([r['values']for r in data['options']],'f')
    np.testing.assert_array_equal(base[1],np.array(read(SOURCE)['options'][38]['values'],'f'))
    first=np.array([0,1,2,*a.choices])
    anchor=base[a.index]
    dest=ROOT/a.name
    design=plans(a.seed,a.ticks)
    valid=['0','4','8','10','12','14','15','16','17','18','v2','v4','v5','v7','v11','v14','v15','v18']
    names=[];scales=[];parts={}
    for k in a.groups:
        t=EXTRA[k]
        parts[k]=np.arange(len(names),len(names)+len(t))
        names+=list(t);scales+=list(t.values())
    assert len(names)==len(set(names))and set(names)<=set(CONFIG),(set(names)-set(CONFIG))
    ix=np.array([KEYS.index(n)for n in names]);low,high=np.array([CONFIG[k][:2]for k in names]).T
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'plan.json',dict(settings=vars(a),checks=checks,sha=sha(src),code=sha(Path(__file__)),scales=scales,
         names=names,design=design,valid=valid,runner=sha(Path(rig.__file__)),
         parent=sha(Path(__file__).with_name('trainB84.py'))))
    updates=[];journal=[]
    def display(i,loss,t,r):
        print(i,t,round(float(loss),2),r['pos'],r['n1'],r['n'],'weak/one/nom_w/nom_1/leg/gyro/hr/fr/center',*np.round(
            [r[k]*s for k,s in [('weakest',1000),('min1',1000),('nominal_weak',1000),('nominal_one',1000),
                 ('leg_nom',1),('gyro_nom',1),('hr_nom',1),('fr_nom',1),('nominal_center',1000)]],4),
            round(time.monotonic()-start,1),flush=True)
    def stats(x,labels,i):
        r=describe(x,labels,i)
        take=np.array([s in ('0','4','6','8')for s in labels])
        for k,v in [('leg_nom','leg_late'),('gyro_nom','gyro_late'),('hr_nom','load_hr'),('fr_nom','load_fr')]:
            r[k]=float(x[v][i,take].mean())
        return r
    def encode(xs):
        v=np.tile(anchor,(len(xs),1))
        v[:,ix]=np.clip(anchor[ix]+xs*scales,low,high)
        return v
    with mp.get_context('fork').Pool(a.workers,initializer=rig.init,initargs=(design,[]))as pool:
        def assess(bank,tags,n):
            return merit(records(pool,bank,tags,n),tags,a)
        l,q=assess(base[first],valid,a.ticks)
        initial=[]
        for i,k in enumerate(first):
            r=stats(q,valid,i);display(k,l[i],'start',r)
            initial.append(dict(index=int(k),values=base[k].tolist(),edit=data['options'][k]['meta'],merit=float(l[i]),metrics=r))
        save(dest/'initial.json',initial)
        if a.auto:anchor=base[first[3+np.argmin(l[3:])]]
        best=np.zeros(len(ix));mu=best.copy();hist=mu.copy();sigma=1.;bestloss=None
        for it in range(a.gens):
            k=([a.groups[it%len(a.groups)]]if it%3!=2 else rng.choice(a.groups,min(3,len(a.groups)),replace=False).tolist())
            block=np.concatenate([parts[v]for v in k])
            if len(block)>19:block=np.sort(rng.choice(block,19,replace=False))
            rad=a.radius*(.26+.74*(1.-it/a.gens))*sigma*[1.45,.91,.71,1.15,.52][it%5]
            eps=np.zeros((a.pairs,len(ix)));eps[:,block]=rng.normal(size=(a.pairs,len(block)))*rad
            if it:eps[-1]=.62*hist+.39*eps[-1]
            z=np.clip(np.vstack([best,mu,mu+eps,mu-eps]),-1.72,1.72)
            # Vary the late horizon. A packet disturbance can occur several
            # seconds after the first contact transfer.
            tags=[('0','4','8')[it%3],str(rng.integers(11,16)),str(rng.integers(16,19)),'v'+str(rng.integers(19,50))]
            if it%3==1:tags.append('v'+str(rng.integers(0,19)))
            n=min(a.ticks,[324,415,491,357,555][it%5])
            rates,x=assess(np.vstack([base[:2],encode(z)]),tags,n)
            order=np.argsort(rates[2:]+1.2*np.mean(z*z,axis=1),kind='stable')
            # The current best remains a baseline. Archive provisional
            # generation winners, so no isolated schedules determine selection.
            win=z[order[0]].copy()
            elite=np.average(z[order[:4]],axis=0,weights=[7,4,2,1])
            hist=.43*hist+.57*(elite-mu);mu=.19*mu+.81*elite
            if it%a.interval==0 or it==a.gens-1:
                probe=np.array([best,mu,win])
                cost,q=assess(np.vstack([base[:2],encode(probe)]),valid,a.ticks)
                if bestloss is not None:np.testing.assert_allclose(bestloss,cost[2],atol=1.e-6,rtol=0.)
                for j,v in enumerate(encode(probe)):
                    updates.append(dict(gen=it,kind=j,merit=float(cost[2+j]),metrics=stats(q,valid,2+j),values=v.tolist()))
                ii=int(np.argmin(cost[2:]))
                best=probe[ii].copy();bestloss=cost[ii+2]
                sigma=min(1.14,sigma*1.05) if ii else max(.4,sigma*.92)
                mu=best*.67+mu*.33
                display(it,bestloss,'fit' if ii else 'same',updates[-3+ii]['metrics'])
                save(dest/f'choice-{it:03d}.json',updates[-3+ii])
            journal.append(dict(gen=it,labels=tags,n=n,indices=block.tolist(),loss=rates.tolist(),sigma=sigma,
              mu=mu.tolist(),best=best.tolist(),rad=rad,win=win.tolist()))
    save(dest/'training.json',journal)
    save(dest/'proposals.json',updates)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('--bank',default='b82e');p.add_argument('--auto',action='store_true')
    p.add_argument('--groups',nargs='+',choices=list(EXTRA),default=list(EXTRA))
    p.add_argument('--choices',type=int,nargs='+',default=[3,4,6,12,15,16,17])
    for k,v in dict(index=4,seed=761943,ticks=600,workers=9,pairs=4,gens=54,interval=4,
             radius=.41,track=1.,gait=1.31,heat=1.27,center=1.).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
