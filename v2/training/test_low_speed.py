"""Offline integration tests. No DDS, ROS, network or GPU is needed."""
import argparse,csv,hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import baseline as b
from s10 import temperature,motion,field
from s10.batch import Starts,Domain

WEIGHTS=Path('models/s10_low_speed.onnx')
class PolicyContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official=b.policy_session(b.POLICY)
        cls.candidate=b.policy_session(WEIGHTS)

    def test_hash(self):
        info=json.loads(WEIGHTS.with_suffix('.json').read_text())
        self.assertEqual(info['original_sha256'],b.POLICY_SHA256)
        self.assertEqual(hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),info['policy_sha256'])
        self.assertEqual(info['sdk_interface'],[57,16])
        self.assertEqual(info['opset'],18)
        self.assertEqual(set(info['parameters']),{'forward','lateral','turn'})

    def test_high_speed_and_tilt_parity(self):
        rng=np.random.default_rng(77)
        tests=rng.normal(0.,.6,(288,57)).astype('f')
        tests[:,3:6]*=.07;tests[:,5]=-1.
        for i,x in enumerate(tests):
            if i<144:
                d=rng.normal(size=3)
                x[6:9]=(d/np.linalg.norm(d)*rng.uniform(.191,1.5)).astype('f')
            else:
                x[6:9]=rng.uniform(-.065,.065,3)
                x[4]=.30
            ref=self.official.run(None,{'obs':x[None]})[0]
            actual=self.candidate.run(None,{'obs':x[None]})[0]
            np.testing.assert_array_equal(actual,ref)

    def test_cold_idle(self):
        q=b.initial_state(b.load_model(),'flat')
        x=b.observation(q,np.zeros(3),np.zeros(16,np.float32))
        np.testing.assert_array_equal(self.official.run(None,{'obs':x})[0],
                                      self.candidate.run(None,{'obs':x})[0])

    def test_factory_when_inverted(self):
        x=np.zeros((1,57),'f')
        x[0,5]=1.
        for axis in np.eye(3):
            x[0,6:9]=axis*.05
            np.testing.assert_array_equal(self.official.run(None,{'obs':x})[0],
                                          self.candidate.run(None,{'obs':x})[0])

    def test_previous_action_mode(self):
        meta=json.loads(WEIGHTS.with_suffix('.json').read_text())
        sim=Starts().batch([0])
        sim.obs[0,7]=.05
        for _ in range(25):
            a=self.candidate.run(None,{'obs':sim.obs})[0]
            legs=a[0,:12]*meta['leg_grid']
            np.testing.assert_array_equal(legs,np.rint(legs))
            sim.step(a)
        idle=sim.obs.copy()
        idle[0,6:9]=0.
        # Mimic a wheel pattern shared with an ordinary stop. Unquantized
        # previous leg actions should prevent the compact hold.
        idle[0,42]+=.375/meta['leg_grid']
        np.testing.assert_array_equal(self.official.run(None,{'obs':idle})[0],
                                      self.candidate.run(None,{'obs':idle})[0])

    def test_pure_commands(self):
        # Loose regression bounds, not the physical acceptance criteria.
        for i,(label,cmd) in enumerate(b.cases(False)):
            if label=='idle':continue
            with self.subTest(command=label):
                row,trace=b.trial(b.load_model(),self.candidate,'flat',cmd,seconds=10,settle=5)
                np.testing.assert_array_equal(trace['obs'][:,6:9],np.tile(cmd,(500,1)))
                self.assertGreater(row['mean_body'][i-1],.03)
                self.assertLess(row['mean_body'][i-1],.07)
                self.assertGreater(row['steady_mean_body'][i-1],0.)
                self.assertGreater(row['net_start_frame'][i-1],.25)
                self.assertLess(row['max_tilt_deg'],6.)
                self.assertGreater(row['min_height'],.35)
                self.assertTrue(np.isfinite(trace['joint_torque']).all())
                self.assertTrue(np.all(np.abs(trace['joint_torque'])<=np.tile([50.,50.,50.,14.],4)+1.e-6))
                np.testing.assert_array_equal(trace['obs'][1:,41:],trace['actions'][:-1])

    def test_switch_and_stop(self):
        starts=Starts()
        sim=starts.batch([0],1)
        for cmd in ([.05,0,0],[0,.05,0],[0,0,.05],[0,0,0],[-.05,0,0],[0,0,0]):
            sim.obs[0,6:9]=cmd
            metrics=[]
            for _ in range(150):
                act=self.candidate.run(None,{'obs':sim.obs})[0]
                metrics.append(sim.step(act)[0].copy())
            h=np.stack(metrics)
            self.assertTrue(np.isfinite(h).all())
            self.assertGreater(h[:,3].min(),.34)
            self.assertFalse(h[:,46].any())
            if any(cmd):
                self.assertGreater(h[-60:,:3].mean(0)@np.array(cmd),0.)
            else:
                self.assertLess(np.linalg.norm(h[-50:,:2].mean(0)),.01)

    def test_contact_variants(self):
        for shape in ('cylinder','sphere','capsule'):
            model=b.load_model(wheel_shape=shape)
            self.assertAlmostEqual(model.body_mass.sum(),18.987425,places=5)
            self.assertEqual(model.nv,22)

class InputProfileTests(unittest.TestCase):
    def test_isolated_profiles(self):
        from s10.profiles import PROFILES,TIMED,inputs
        for axis in range(3):
            for key in PROFILES+TIMED:
                q,first=inputs(axis,key)
                p=q*b.DDS_GAIN
                np.testing.assert_array_equal(np.delete(p,axis,axis=1),0.)
                self.assertFalse(np.any(p[-150:]))
                active=p[first:first+500,axis]
                self.assertEqual(len(q),650+2*first)
                if key=='interrupt':
                    self.assertEqual(np.flatnonzero(active==0.).tolist(),
                                     [100,250,251,400,401,402,403,404])
                elif key=='rounded':
                    self.assertLessEqual(abs(float(active[0])-.05),float(b.DDS_GAIN[axis])/254.)
                elif key=='dither':
                    np.testing.assert_allclose([active.min(),active.max()],[.048,.052],atol=1.e-7)
                else:
                    np.testing.assert_allclose(active,.05,atol=1.e-7)
                if key=='ramp':
                    self.assertEqual(first,50)
                    self.assertTrue((np.diff(p[:first,axis])>0).all())
                    np.testing.assert_array_equal(p[:first],p[-151:-201:-1])

    def test_delayed_and_missing_updates(self):
        from s10.profiles import EVENTS,TIMED,inputs,timing,describe
        from s10.sdk_replay import series
        plans=[timing(k) for k in TIMED]
        for k,p in enumerate(plans):
            self.assertEqual(p.shape,(650,2))
            np.testing.assert_array_equal(p[:,0],plans[0][:,0])
            self.assertEqual((p[:,0].min(),p[:,0].max()),(0,10))
            np.testing.assert_array_equal(p[list(EVENTS),1],k)
            self.assertEqual(int((p[:,1]!=0).sum()),len(EVENTS) if k else 0)
        raw=inputs(1,'missed')[0]
        d=dict(raw=raw,pose=np.zeros((651,5)),speed=np.zeros((651,16)),
               target=np.zeros((650,2,16)),peak=np.ones((650,16)),
               squared=np.ones((650,16)),warm=np.zeros((451,5)),schedule=plans[1])
        self.assertEqual(describe(1,'missed',d)['missed_ticks'],9)
        d['target'][EVENTS[0],0,0]=.1
        with self.assertRaises(AssertionError):describe(1,'missed',d)
        for p in (plans[1][1:],plans[1].astype('f'),plans[1]+20,-plans[1]):
            with self.assertRaises(ValueError):series(None,None,raw,5,'seated',.5,5,p)
        p=plans[2].copy()
        p[0,1]=2
        with self.assertRaises(ValueError):series(None,None,raw,5,'seated',.5,5,p)

    def test_separate_motion_and_rest(self):
        from s10.profiles import describe,inputs
        d={'raw':inputs(0,'ramp')[0],'warm':np.zeros((451,5)),
           'pose':np.zeros((751,5)),'speed':np.zeros((751,16)),
           'target':np.zeros((750,2,16)),'squared':np.ones((750,16)),
           'peak':np.ones((750,16))}
        d['pose'][:,0]=np.minimum(np.arange(751),600)*.001
        d['pose'][650:700,1]=.018
        r=describe(0,'ramp',d)
        np.testing.assert_allclose(r['mean'],[.05,0.,0.])
        self.assertEqual(r['positive_s'],10)
        self.assertAlmostEqual(r['stop_slip_m'],.018)
        d['peak'][0,1]=.2
        with self.assertRaises(ValueError):describe(0,'ramp',d)

class MeasurementTests(unittest.TestCase):
    def test_sustained_physx_body_motion_and_motor_order(self):
        from s10.physx_endurance import series
        h=np.zeros((1000,30))
        h[:,5]=.42
        h[:,0]=.05
        h[:,4]=np.arange(1,1001)*.001
        h[:,10:26]=np.arange(16)**2
        h[:50,0]=-.02
        h[500:,25]=100.
        h[700,3]=.013
        anchor=[0.,0.,.42,np.pi/2]
        order=list(range(15,-1,-1))
        r=series(h,anchor,order,0,5.)
        self.assertEqual(r['n_positive'],19)
        self.assertEqual(r['n_half'],19)
        self.assertTrue(r['correct'])
        self.assertAlmostEqual(r['max_off_m'],.013)
        self.assertAlmostEqual(r['net'][0],1.)
        self.assertAlmostEqual(r['first'],.043)
        self.assertAlmostEqual(r['last'],.05)
        self.assertEqual(r['interval_loads'][0][0],15.)
        self.assertEqual(r['interval_loads'][1][0],10.)
        self.assertAlmostEqual(r['rms'][0],np.sqrt(162.5))
        with self.assertRaises(ValueError):series(h,anchor,order,0,3.)
        with self.assertRaises(ValueError):series(h[:-1],anchor,order,0,5.)
        with self.assertRaises(ValueError):series(h,anchor,[1]*16,0,5.)
        h[:,2]=.05
        h[500,5]=.21
        r=series(h,anchor,order,2,5.)
        self.assertFalse(r['correct'])
        self.assertAlmostEqual(r['net'][2],1.)
        self.assertAlmostEqual(r['max_off_m'],1.)

    def test_sensors_only(self):
        from s10.sensing import PROBES,CHANNELS,Measured
        x=np.random.default_rng(271).normal(0.,.04,(2,57)).astype('f')
        x[:,5]=-1.
        protected=np.setdiff1d(np.arange(57),CHANNELS)
        first=x.copy()
        for cfg in PROBES.values():
            m=Measured(cfg)
            y=m(0,x)
            np.testing.assert_array_equal(x,first)
            np.testing.assert_array_equal(y[:,protected],x[:,protected])
            self.assertTrue(np.isfinite(y).all())
            if cfg.stale_period:
                prev=m(cfg.stale_period-2,x)
                z=m(cfg.stale_period-1,x+.15)
                np.testing.assert_array_equal(z[:,CHANNELS],prev[:,CHANNELS])
                np.testing.assert_array_equal(z[:,protected],(x+.15)[:,protected])

    def test_repeated_single_axis_schedule(self):
        from s10.cycles import schedule,COUNT,OFF
        from s10.protocol import commands
        self.assertEqual(len(list(schedule())),6)
        for on,axis,spec in schedule():
            seq=commands(spec).reshape(COUNT,-1,3)
            self.assertEqual(seq.shape,(5,(on+3)*50,3))
            np.testing.assert_array_equal(seq[:,-OFF*50:],0.)
            np.testing.assert_allclose(seq[:,:on*50],np.tile(.05*np.eye(3)[axis],(COUNT,on*50,1)))

class ApproachChecks(unittest.TestCase):
    def test_approach_margin_separates_delayed_arrival_from_stalling(self):
        from s10.approach import schedule,clearance,check_clearance
        s=next(t for t,_ in schedule(123,2) if t.terrain=='stairs')
        goal=s.start+.48+.96
        t=round(s.leadin*50)
        x=np.zeros((t+351,3))
        x[:,2]=s.height*4+.4
        x[-50:,0]=goal
        def assess(passed):
            d=clearance(s,x)
            check_clearance(dict(clearance=d,clear=passed,upright=True))
            return d
        d=assess(True)
        self.assertEqual((d['first_cross_s'],d['final_valid_ticks']),(6.02,50))
        x[-50,0]-=.001
        d=assess(False)
        self.assertEqual(d['final_valid_ticks'],49)
        self.assertAlmostEqual(d['x_margin_m'],-.001)
        x[-50,0]=goal
        x[-19,2]=s.height*4+.25
        self.assertEqual(assess(False)['final_valid_ticks'],18)
        x[-19,2]+=.01
        x[1,1]=-2.5
        self.assertEqual(assess(False)['lane_margin_m'],0.)
        x[:,0]=0.
        self.assertIsNone(assess(False)['first_cross_s'])
        d['final_valid_ticks']=60
        with self.assertRaises(ValueError):check_clearance(dict(clearance=d,clear=False,upright=True))
        with self.assertRaises(ValueError):clearance(s,x[:-1])

    def test_obstacle_forces_match_independent_integrator(self):
        import mujoco as mj
        from s10.protocol import Trial,Initial,rollout
        from s10.terrain import obstacle
        from s10.batch import prepare
        model=obstacle(.055,'step',1.24)
        stock=b.policy_session(b.POLICY)
        wheel={model.body(k+'_wheel').id:i for i,k in enumerate(('fl','fr','hl','hr'))}
        curb=model.geom('curb').id
        ref=np.zeros((3000,4))
        class Monitor:
            def before(self,d):pass
            def after(self,i,d):
                for j,c in enumerate(d.contact):
                    g,h=c.geom
                    if g!=curb and h!=curb:continue
                    body=model.geom_bodyid[h if g==curb else g]
                    if body in wheel:
                        f=np.empty(6)
                        mj.mj_contactForce(model,d,j,f)
                        ref[i,wheel[body]]+=f[0]
        cmd=np.array([.85,0.,0.],'f')
        _,truth=b.trial(model,stock,'flat',cmd,seconds=3,monitor=Monitor())
        d,o=prepare(model,stock)
        spec=Trial('unit',((3.,*cmd),),'step',.055,1.24)
        init=Initial(model,d,o,Domain(),20)
        boxes=np.full((150,20,4),np.nan,'f')
        reference,_=rollout(stock,spec,model,init)
        measured,history=rollout(stock,spec,model,init,True,boxes=boxes)
        self.assertEqual(reference,measured)
        np.testing.assert_array_equal(history[1],truth['actions'])
        self.assertTrue((ref.max(0)>1.).all())
        self.assertEqual(float(ref[:500].max()),0.)
        np.testing.assert_array_equal(boxes.reshape(-1,4),ref.astype('f'))
        with self.assertRaises(ValueError):
            rollout(stock,spec,model,init,boxes=boxes[:,:10])

    def test_obstacle_alignment(self):
        from s10.impact import windows,check_record
        h=np.zeros((450,48),'f')
        h[160:172,6:8]=[3.,4.]
        h[160:172,10]=4.
        h[160:172,12:28]=9.
        box=np.zeros((450,20,4),'f')
        box[159,8,0]=.5
        check_record(windows(h,box,100))
        self.assertIsNone(windows(h,box,100)['ms'])
        box[160,19,1]=1.
        box[161,0,:2]=[20.,10.]
        row=windows(h,box,100)
        check_record(row)
        self.assertEqual(row['ms'],1219)
        self.assertEqual(row['wheel_ms'],[1220,1219,None,None])
        self.assertEqual(row['phases']['incoming']['gyro_rms'],0.)
        self.assertEqual(row['phases']['hit']['gyro_rms'],5.)
        self.assertEqual(row['phases']['hit']['torque_rms'],3.)
        self.assertEqual(row['phases']['hit']['box_peak_N'],30.)
        self.assertAlmostEqual(row['phases']['hit']['box_impulse_Ns'],.031)
        self.assertEqual(row['phases']['climb']['gyro_rms'],0.)
        row['phases'].pop('recovery')
        with self.assertRaises(ValueError):check_record(row)
        box[:]=0.
        box[-1,0,3]=12.
        self.assertEqual(list(windows(h,box,100)['phases']),['incoming'])
        box[1]=np.nan
        with self.assertRaises(ValueError):windows(h,box,100)

    def test_switch_load_intervals(self):
        from s10.approach import phases,check_phases,paired_phases
        def record(scale):
            history=np.zeros((450,48),'f')
            history[:100,6:12]=1.
            history[100:150,6:12]=3.
            history[150:,6:12]=2.
            history[:,6:12]*=scale
            history[:,7]=0.
            history[:,12:28]=history[:,9:10]**2
            rms=scale*np.sqrt((100+9*50+300*4)/450)
            return dict(gyro_rms=rms,leg_delta_rms=rms,per_joint_rms=[rms]*16,torque_rms=rms,
                        torque_peak=3.*scale,total_abs_power_W=scale*(100+3*50+2*300)/450,
                        phases=phases(history,2.))
        a=record(1.)
        check_phases(a,2.)
        self.assertAlmostEqual(a['phases']['first']['torque_rms'],3.)
        self.assertAlmostEqual(a['phases']['forward']['torque_rms'],np.sqrt(1650/350))
        doc=dict(trials={'one':dict(official=a,candidate=record(.8)),
                         'two':dict(official=a,candidate=record(1.4))})
        cases=[dict(case=name,axis='y',slow_s=2.,official_clear=True,candidate_clear=name=='one')
               for name in doc['trials']]
        grouped,rows=paired_phases(doc,cases)
        self.assertEqual(len(rows),8)
        all_y,both_y=[r for r in grouped if r['phase']=='first' and r['axis']=='y']
        self.assertEqual((all_y['n'],both_y['n']),(2,1))
        self.assertAlmostEqual(all_y['candidate_torque_peak'],3.3,places=6)
        self.assertEqual((all_y['increased_torque_peak'],both_y['increased_torque_peak']),(1,0))
        self.assertAlmostEqual(both_y['candidate_torque_peak'],2.4,places=6)
        a['phases']['forward']['total_abs_power_W']+=1.
        with self.assertRaises(ValueError):check_phases(a,2.)
        with self.assertRaises(ValueError):phases(np.zeros((450,48)),1.5)

    def test_obstacle_schedule_and_equal_commands(self):
        from s10.approach import schedule, job_meta, summarize
        from s10.protocol import commands
        from dataclasses import asdict
        pairs=list(schedule(351,2))
        self.assertEqual(len(pairs),18)
        self.assertEqual(pairs,list(schedule(351,2)))
        self.assertNotEqual(pairs,list(schedule(352,2)))
        with self.assertRaises(ValueError):list(schedule(351,3))
        doc=dict(meta=job_meta(WEIGHTS,351,2),trials={})
        for i,(s,domain) in enumerate(pairs):
            c=commands(s)
            self.assertEqual(len(c),350+round(s.leadin*50))
            self.assertEqual(domain==Domain(),i<9)
            np.testing.assert_allclose(c[:,1:][-350:],0.)
            np.testing.assert_allclose(c[-350:,0],s.commands[-1][1])
            np.testing.assert_allclose(c[:-350,i%3],.05)
            self.assertTrue((np.count_nonzero(c,axis=1)==1).all())
            result=dict(clear=True,upright=True,progress=4.,peak_tilt_deg=9.,
                        gyro_rms=.3,leg_delta_rms=.1,torque_rms=2.,torque_peak=8.,
                        per_joint_rms=[2.]*16,total_abs_power_W=12.,
                        command_sha256=hashlib.sha256(c.tobytes()).hexdigest())
            doc['trials'][s.name]=dict(spec=asdict(s),domain=asdict(domain),
                 official=dict(result,clear=i!=2),candidate=dict(result,clear=i!=6))
        total,rows=summarize(json.loads(json.dumps(doc)),WEIGHTS,351,2)
        self.assertEqual((total['all']['lost'],total['all']['gained']),(1,1))
        self.assertEqual((total['x']['lost'],total['yaw']['gained']),(1,1))
        self.assertEqual((rows[2]['difference'],rows[6]['difference']),(1,-1))
        from s10.approach import paired_blocks
        groups=paired_blocks(list(reversed(rows)))
        self.assertEqual(len(groups),2)
        self.assertEqual([groups[0][k]for k in ('official','candidate','lost','gained')],[8,8,1,1])
        self.assertEqual(groups[0]['stairs_x'],'loss')
        self.assertEqual(groups[0]['step_yaw'],'gain')
        self.assertEqual(groups[1]['candidate'],9)
        with self.assertRaises(ValueError):paired_blocks(rows[1:])
        with self.assertRaises(ValueError):paired_blocks(rows+[rows[-1]])
        with self.assertRaises(ValueError):paired_blocks([dict(rows[0],mass=9.),*rows[1:]])
        doc['trials'][s.name]['candidate']['command_sha256']='incorrect'
        with self.assertRaises(ValueError):summarize(doc,WEIGHTS,351,2)
        del doc['trials'][s.name]
        with self.assertRaises(ValueError):summarize(doc,WEIGHTS,351,2)

class IndependentOdometry(unittest.TestCase):
    def test_rolling_second_handles_irregular_times_and_a_trailing_fraction(self):
        t=np.array([0.,.4,1.3,1.53,2.6,3.14,3.81])
        p=np.array([0.,.054,.023,.038,.09,.07,.012])
        r=motion.progress_windows(t,p)
        self.assertAlmostEqual(r['entry_backslide'],.031)
        self.assertAlmostEqual(r['entry_peak_s'],.4)
        self.assertAlmostEqual(r['entry_trough_s'],1.3)
        self.assertAlmostEqual(r['rolling_start_s'],2.81)
        self.assertAlmostEqual(r['min_rolling_second'],p[-1]-np.interp(2.81,t,p))
        self.assertNotIn('min_rolling_second',motion.progress_windows(t[:2],p[:2]))
        # A change of slope at the right endpoint can define the minimum.
        t=np.array([0.,.1,.62,1.4,2.])
        p=np.array([0.,.02,.021,-.02,.07])
        self.assertAlmostEqual(motion.progress_windows(t,p)['rolling_start_s'],.4)

    def test_idle_drift_is_separate_from_observed_motion(self):
        def write(file,velocity,command,tmax=2.):
            with file.open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(motion.FIELDS)
                for t in np.linspace(0,tmax,11):
                    w.writerow([t,0.,t*velocity,np.pi*.5,command,0.,0.])
            return file
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            a=write(p/'a.csv',-.003,.05)
            q=write(p/'candidate.csv',.049,.05)
            zero=write(p/'zero.csv',-.008,0.)
            r=motion.compare(a,q,0,zero,zero)
            self.assertFalse(r['official']['signed_motion_positive'])
            self.assertAlmostEqual(r['official']['difference_from_idle']['body_mean'][0],.005)
            self.assertAlmostEqual(r['candidate']['body_mean'][0],.049)
            self.assertAlmostEqual(r['candidate']['difference_from_idle']['net_in_start_frame'][0],.114)
            self.assertNotIn('idle',motion.compare(a,q,0)['candidate'])
            with self.assertRaises(ValueError):motion.compare(a,q,0,zero)
            with self.assertRaises(ValueError):motion.compare(a,q,0,a,q)
            with self.assertRaises(ValueError):motion.compare(a,q,0,zero,write(p/'bad.csv',0.,0.,3.))

    def test_wrapped_yaw_and_translation(self):
        t=np.linspace(0,10,501)
        start=3.12
        yaw=(start+.05*t+np.pi)%(2*np.pi)-np.pi
        xy=np.ones_like(t)
        pose=np.column_stack((xy,xy,yaw))
        cmd=np.tile([.0,.0,.05],(len(t),1))
        row=motion.report(t,pose,cmd,2)
        np.testing.assert_allclose(row['body_mean'],[0.,0.,.05],atol=1e-12)
        self.assertEqual(row['positive_seconds'],10)
        self.assertEqual(row['max_planar_radius_m'],0.)
        self.assertRaises(ValueError,motion.report,t,pose,cmd,1)
        cmd[37,0]=.001
        self.assertRaises(ValueError,motion.report,t,pose,cmd,2)
        pose=np.column_stack([-.05*t,xy,np.pi*.5*xy])
        row=motion.report(t,pose,np.tile([0.,.05,0.],(len(t),1)),1)
        np.testing.assert_allclose(row['body_mean'],[0.,.05,0.],atol=1e-12)

    def test_against_saved_paths(self):
        for axis,tag in enumerate(('x','y','yaw')):
            with np.load(Path('results/official-flat')/('physical_'+tag+'.npz')) as f:
                t=np.arange(len(f['states']))*.02
                cmd=np.tile(.05*np.eye(3)[axis],(len(t),1))
                row=motion.report(t,f['states'][:,[0,1,3]],cmd,axis)
                np.testing.assert_allclose(row['body_mean'],f['body_increments'].sum(0)/10.,atol=1.e-10)

class FieldChecks(unittest.TestCase):
    @staticmethod
    def csv_file(path,header,records):
        with path.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(header)
            w.writerows(records)
        return path

    def test_condition_matched_repeats(self):
        from s10 import repeats
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            def emit(file,fields,rows):
                return self.csv_file(root/file,fields,rows)
            def pose(name,v,cmd=.05):
                emit(name,motion.FIELDS,[(t,v*t,0.,0.,cmd,0.,0.) for t in range(3)])
            pose('slow.csv',.01)
            pose('fast.csv',.05)
            pose('still.csv',0.,0.)
            pose('back.csv',-.004)
            for file,v in [('base.csv',0.),('warmer.csv',1.2)]:
                emit(file,('time_s',*temperature.NAMES),
                     [(t,40.+v*t,*([40.]*15)) for t in range(3)])
            emit('surface.csv',field.GAIT,[(t,.05,0.,0.,-1.,t,t,*([0.]*12)) for t in (0.,.04,.08)])
            hurdles=emit('steps.csv',field.TRIALS,[('step','a','1','0')])
            def make(cases):
                return emit('logs.csv',(*repeats.FIELDS,*repeats.IDLE),cases)
            entries=[('hall','a','official','linear_x','slow.csv','fast.csv','still.csv','still.csv'),
                     ('hall','b','candidate','linear_x','slow.csv','back.csv','',''),
                     ('hall','a','official','motor','base.csv','warmer.csv','',''),
                     ('hall','a','official','driver','base.csv','base.csv','',''),
                     ('hall','a','official','gait','surface.csv','surface.csv','','')]
            doc,pairs=repeats.compare(make(entries),hurdles)
            json.dumps(doc,allow_nan=False)
            self.assertEqual(len(doc['obstacles']['overall']['lost']),1)
            self.assertEqual(doc['absent_kinds'],['angular_yaw','linear_y'])
            self.assertTrue(doc['repeated_contents'])
            by={r['kind']:r for r in doc['groups']}
            self.assertTrue(by['linear_x']['both_orders'])
            self.assertEqual(by['linear_x']['with_idle'],1)
            self.assertEqual(by['linear_x']['candidate_nonpositive'],['b'])
            self.assertFalse(by['motor']['both_orders'])
            self.assertEqual(by['motor']['largest_rise_gap']['joint'],b.NAMES[0])
            self.assertAlmostEqual(by['motor']['largest_rise_gap']['degC'],2.4)
            self.assertEqual(by['gait']['flagged'],['a'])
            self.assertEqual(by['driver']['flagged'],['a'])
            self.assertTrue(any('identical_pair_contents' in r['alerts'] for r in doc['trials']))
            stats=next(r for r in doc['statistics']if r['metric']=='body_mean_m_s')
            self.assertEqual((stats['n'],stats['increased'],stats['decreased']),(2,1,1))
            self.assertAlmostEqual(stats['official_first_mean_delta'],.04)
            self.assertAlmostEqual(stats['candidate_first_mean_delta'],-.014)
            self.assertAlmostEqual(stats['delta_median'],.013)
            self.assertTrue(all(r['delta']==r['candidate']-r['official'] for r in pairs))
            bad=(*entries[0][:-1],'')
            for g in [[],entries[:1]*2,[bad],[(*entries[0][:2],'bad',*entries[0][3:])],
                      [entries[0],(*entries[2][:2],'candidate',*entries[2][3:])]]:
                with self.assertRaises(ValueError):repeats.compare(make(g))

    def test_measured_gait(self):
        self.assertEqual(list(field.LEGS),[j for j in b.NAMES if '_wheel_' not in j])
        with tempfile.TemporaryDirectory() as folder:
            def make(name,origin,steps,axis=0):
                data=([origin+t,*list(.05*np.eye(3)[axis]),-1.,3*t,4*t,*([2*t]*12)] for t in steps)
                return self.csv_file(Path(folder)/name,field.GAIT,data)
            a=make('a.csv',17.,np.arange(11)/100.)
            b1=make('b.csv',21.,[0.,.02,.06,.10])
            result=field.gait(a,b1)
            self.assertEqual(result['intervals'],5)
            self.assertEqual(result['sources']['candidate']['gaps_over_period'],2)
            self.assertAlmostEqual(result['candidate']['leg_delta_rms_rad_s'],.04)
            self.assertAlmostEqual(result['candidate']['gyro_xy_rms_rad_s'],.1*np.sqrt(11))
            self.assertAlmostEqual(result['candidate']['tilt_max_deg'],0.)
            np.testing.assert_allclose(list(result['delta'].values()),0.,atol=1.e-10)
            for bad in [make('wrong.csv',0.,[0.,.05,.10],2),
                        make('dup.csv',0.,[0.,.05,.05,.10]),
                        make('later.csv',0.,[0.,.05,.11])]:
                with self.assertRaises(ValueError):
                    field.gait(a,bad)

    def test_paired_obstacles(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'trials.csv'
            supplied=[('step','1',1,0),('step','2',0,1),
                      ('ramp','1',0,0),('ramp','2',1,1)]
            report=field.obstacles(self.csv_file(p,field.TRIALS,supplied))
            self.assertEqual(report['overall']['total'],4)
            self.assertEqual(report['overall']['rate_delta'],0.)
            self.assertEqual(report['overall']['both_failed'],1)
            self.assertEqual(report['conditions']['step']['lost'][0]['pair'],'1')
            self.assertEqual(report['conditions']['step']['gained'][0]['pair'],'2')
            for bad in [supplied*2,[],[('step','1',1,'unclear')]]:
                with self.assertRaises(ValueError):
                    field.obstacles(self.csv_file(p,field.TRIALS,bad))


class TemperatureComparison(unittest.TestCase):
    def test_alignment(self):
        # Synthetic CSVs only test I/O and arithmetic, never robot results.
        self.assertEqual(temperature.NAMES,b.NAMES)
        with tempfile.TemporaryDirectory() as d:
            def write(name,samples):
                file=Path(d)/name
                with file.open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['time_s',*b.NAMES])
                    for time,reading in samples:w.writerow([time]+[reading]*16)
                return file
            a=write('a.csv',[(11,25),(13,29),(21,32)])
            c=write('b.csv',[(7,26),(12,32),(17,31)])
            result=temperature.compare(a,c)
            item=result['joints'][b.NAMES[7]]['delta']
            self.assertAlmostEqual(item['rise'],-2.)
            self.assertAlmostEqual(item['peak'],0.)
            self.assertAlmostEqual(item['max_rise_gap'],.875)
            self.assertAlmostEqual(item['at_s'],5.)
            self.assertEqual(result['positive_differences']['rise'],[])
            self.assertEqual(result['positive_differences']['max_rise_gap'],b.NAMES)
            self.assertEqual(result['max_abs_start_gap_degC'],1.)
            self.assertIsNone(result['data_checks']['official']['matches_sdk_constant_degC'])
            fixed=write('sdk.csv',[(0,40.),(10,40.)])
            flags=temperature.compare(fixed,fixed)
            self.assertTrue(flags['same_file_contents'])
            self.assertEqual(flags['data_checks']['candidate']['matches_sdk_constant_degC'],40.)
            self.assertEqual(flags['data_checks']['official']['constant_joints'],b.NAMES)
            for bad in [[(0,20),(1,21)],[(0,20),(0,21)],[(0,20),(10,float('nan'))]]:
                with self.assertRaises(ValueError):
                    temperature.compare(a,write('invalid.csv',bad))

if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--policy',type=Path,default=WEIGHTS)
    cfg,rest=p.parse_known_args()
    WEIGHTS=cfg.policy
    unittest.main(argv=['test_low_speed.py',*rest])
