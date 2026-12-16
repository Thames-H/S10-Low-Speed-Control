"""Transient steering and stance recovery between a step and a forward roll.

Use only the current SDK observation, previous setpoints and the factory
proposals. The mean abduction setpoint must move outward at each selected
sample. Once the factory model takes over, its continuous outputs clear
the low-speed marker. This law has no obstacle sensor or location input.
"""
import torch
from torch import nn
from .control import LEG_GRID,smooth,course_wheels

# Each row holds a lower bound, upper bound, starting value and exploration scale.
CONFIG={
    'end':(-.07,.109,.012,.022),
    'gain':(.0,.95,.24,.15),
    'speed':(.0024,.013,.006,.0026),
    'opening':(.042,.146,.069,.021),
    'limit':(.009,.044,.017,.006),
    'pitch_rate':(.04,.8,.24,.11),
    'pitch_limit':(.006,.042,.017,.006),
    'roll':(-.47,.62,.12,.16),
    'yaw':(-.09,.11,.013,.025),
    'front':(-.075,.061,.004,.022),
    'common':(-.036,.036,-.007,.012),
    'twist':(-.028,.028,.0,.009),
    'wheel':(.10,1.,.56,.17),
    'drive':(.05,1.,.76,.20),
    'mix':(0.,1.,.74,.23),
    'damping':(-1.6,2.6,.39,.61),
    'sag':(-.055,.055,.0,.017),
    'sag_front':(-.035,.035,.0,.013),
    'sag_side':(-.038,.038,.0,.015),
    'knee':(-.13,.13,.0,.045),
}
NAMES=tuple(CONFIG)

def table():
    return torch.tensor(list(CONFIG.values()),dtype=torch.float32).T.contiguous()

def settings(values=None):
    t=table()
    v=t[2].clone()
    for name,x in (values or {}).items():v[NAMES.index(name)]=float(x)
    if not ((v>=t[0])&(v<=t[1])).all():raise ValueError('Invalid stance recovery limits')
    return v

RAMP={
    'gain':(0.,1.,0.),
    'fraction':(.75,1.,.96),
    'accel':(.7,4.5,2.5),
    'cap':(.02,.24,.12),
}

class Ramp(nn.Module):
    """Limit the lag in mean wheel speed while opening a compact stance."""
    def __init__(self,values):
        super().__init__()
        if set(values)-set(RAMP):raise ValueError('Unknown wheel ramp parameter')
        data=[float(values.get(k,r[2])) for k,r in RAMP.items()]
        if not all(lo<=v<=hi for v,(lo,hi,_) in zip(data,RAMP.values())):
            raise ValueError('Wheel ramp outside limits')
        self.register_buffer('params',torch.tensor([data],dtype=torch.float32))

    def forward(self,obs,wheels):
        gain,fraction,accel,cap=self.params.split(1,dim=1)
        target=obs[:,6:7]
        nominal=-.405*wheels.mean(1,True)
        previous=-.405*obs[:,53:].mean(1,True)
        minimum=torch.minimum(target*fraction,previous+.02*accel)
        lag=torch.minimum((minimum-nominal).clamp_min(0.),cap)
        gate=smooth((target-.41)/.23)*smooth((1.36-target)/.28)
        gate=gate*smooth((.068-obs[:,7:9].abs().sum(1,True))/.046)
        gate=gate*smooth((.11-obs[:,3:5].abs().sum(1,True))/.06)
        return wheels-gain*gate*lag/.405

class Level(nn.Module):
    """Fold a rising leg to reduce rocking during the opening motion."""
    def __init__(self,values):
        super().__init__()
        names=('roll','pitch','cap')
        if set(values)!=set(names):
            raise ValueError('Expected roll, pitch and cap for stance leveling')
        data=[float(values[k]) for k in names]
        if not (0.<=data[0]<=.34+1.e-8 and 0.<=data[1]<=.34+1.e-8 and .001<=data[2]<=.033+1.e-8):
            raise ValueError('Invalid stance leveling parameters')
        self.register_buffer('params',torch.tensor([data],dtype=torch.float32))

    def forward(self,obs,front,side):
        roll,pitch,cap=self.params.split(1,dim=1)
        # Gyroscope inputs use 0.25 times the physical rate. The rear
        # knees have the opposite flexion sign from the front pair.
        extra=4.*(roll*obs[:,:1]*front*side-pitch*obs[:,1:2])
        return torch.maximum(-cap,torch.minimum(cap,extra))

class LegRecovery(nn.Module):
    def __init__(self,values=None):
        super().__init__()
        spec=dict(values or {})
        ramp=spec.pop('drive_ramp',None)
        level=spec.pop('leveling',None)
        self.leveling=Level(level) if level is not None else None
        self.drive_ramp=Ramp(ramp) if ramp is not None else None
        support=spec.pop('support',None)
        extension=spec.pop('crest',None)
        self.crest=None
        if extension is not None:
            if support is None:raise ValueError('The extension follows support')
            from .roll_support import Crest
            params=spec.pop('traction',None)
            from .roll_support import Traction
            comfort=spec.pop('comfort',None)
            if comfort is None:
                self.crest=Crest(extension) if params is None else Traction(extension,params)
            else:
                from .roll_support import Comfort
                if params is None:raise ValueError('A traction profile is required')
                self.crest=Comfort(extension,params,comfort)
        grip=spec.pop('grip',None)
        self.grip=None
        if grip is not None:
            from .roll_support import Grip
            if self.crest is None or support is None:raise ValueError('Missing stance state')
            self.grip=Grip(grip)
        pad=spec.pop('pad',None)
        self.pad=None
        if pad is not None:
            from .roll_support import Pad
            if self.grip is None:raise ValueError('Missing support')
            self.pad=Pad(pad)
        rolling=spec.pop('rolling',None)
        response=spec.pop('rolling_response',None)
        if response is not None and rolling is None:
            raise ValueError('rolling_response requires a rolling branch')
        self.prefer_roll=spec.pop('prefer_roll',False)
        if type(self.prefer_roll) is not bool or (self.prefer_roll and rolling is None):
            raise ValueError('prefer_roll requires an explicit rolling branch')
        self.rolling=None
        if rolling is not None:
            from .roll_support import RollExit
            self.rolling=RollExit(rolling,response)
        self.support=None
        if support is not None:
            from .roll_support import Support
            self.support=Support(support)
        self.register_buffer('params',settings(spec)[None])
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('front',torch.tensor([[1.,1.,-1.,-1.]]))

    def specification(self):
        """Save all optional branches and check the reconstructed parameters."""
        from .roll_support import NAMES as SUPPORT,RESPONSE
        def extract(keys,module):
            values=module.params[0].tolist()
            if len(keys)!=len(values):raise ValueError('Incomplete recovery specification')
            return dict(zip(keys,values))
        record=extract(NAMES,self)
        if self.pad is not None:
            from .roll_support import PAD
            record['pad']=extract(PAD,self.pad)
        if self.grip is not None:
            from .roll_support import GRIP
            record['grip']=extract(GRIP,self.grip)
        if self.crest is not None:
            record['crest']=extract(SUPPORT,self.crest)
            if hasattr(self.crest,'trim'):
                from .roll_support import TRACTION
                record['traction']=extract(TRACTION,self.crest.trim)
            if hasattr(self.crest,'posture'):
                from .roll_support import COMFORT
                record['comfort']=extract(COMFORT,self.crest.posture)
        if self.drive_ramp is not None:
            record['drive_ramp']=extract(RAMP,self.drive_ramp)
        if self.leveling is not None:
            record['leveling']=extract(('roll','pitch','cap'),self.leveling)
        if self.support is not None:
            record['support']=extract(SUPPORT,self.support)
        if self.rolling is not None:
            record['rolling']=extract(SUPPORT,self.rolling)
            if self.prefer_roll:
                record['prefer_roll']=True
            if self.rolling.response is not None:
                record['rolling_response']=extract(RESPONSE,self.rolling.response)
        reconstructed=LegRecovery(record)
        a,b=self.state_dict(),reconstructed.state_dict()
        if (a.keys()!=b.keys() or any(not torch.equal(a[k].cpu(),b[k]) for k in a)
                or self.prefer_roll!=reconstructed.prefer_roll):
            raise RuntimeError('Saved recovery does not reconstruct the controller')
        return record

    def forward(self,obs,base,prior):
        p=dict(zip(NAMES,self.params.split(1,dim=1)))
        old=obs[:,41:]
        cmd=obs[:,6:9]
        S,F=self.side,self.front
        # Absolute positive hip angle here means the wheel is closer to
        # the midline. The observation stores angle relative to 0.05.
        actual=.05+(S*obs[:,9:21:3]).mean(1,True)
        projected=.05+.125*(S*old[:,:12:3]).mean(1,True)
        tilt=obs[:,3:5].square().sum(1,True)
        marker=old[:,:12]*LEG_GRID
        known=(marker==marker.round()).all(1,True)&(old[:,:12].abs().amax(1,True)>.04)
        # The forward recovery requires a compact measured stance and
        # unambiguous command. Else retain the preceding transition logic.
        use=known&(actual>p['opening'])&(projected>p['end'])&(cmd[:,:1]>=.19)
        use=use&(cmd[:,1:].abs().sum(1,True)<.11)&(tilt<.025)&(obs[:,5:6]<-.95)
        stage=smooth((projected+.01)/.18)
        gyro=obs[:,2:3]*4.
        hip=(base[:,:12:3]-old[:,:12:3])*.125
        hip=hip+S*F*p['front']+p['common']+F*p['twist']
        hip=hip+p['roll']*obs[:,4:5]-F*p['yaw']*gyro
        # Center this component so changing the body attitude cannot
        # counteract the per-tick outward progress of the two pairs.
        hip=(hip-S*(hip*S).mean(1,True))*p['gain']
        speed=torch.minimum(p['speed'],p['limit']*.86)
        amp=(p['limit']-speed)/hip.abs().amax(1,True).clamp_min(1.e-6)
        hip=old[:,:12:3]+(hip*amp.clamp_max(1.)-speed*S)/.125
        # Preserve the upper/lower leg midpoint during common flexion.
        fold=F*(p['sag']+p['sag_front']*F+p['sag_side']*S+p['knee']*(projected-.08))
        if self.leveling is not None:
            fold=fold+self.leveling(obs,F,S)
        thigh=(base[:,1:12:3]-old[:,1:12:3])*.25-.5*fold
        knee=(base[:,2:12:3]-old[:,2:12:3])*.25+fold
        def filtered(prev,v):
            u=v*p['pitch_rate']
            return prev+torch.maximum(-p['pitch_limit'],torch.minimum(p['pitch_limit'],u))/.25
        legs=torch.stack((hip,filtered(old[:,1:12:3],thigh),filtered(old[:,2:12:3],knee)),2).flatten(1)
        legs=torch.round(legs*LEG_GRID)/LEG_GRID
        drive=base[:,12:]
        mean=drive.mean(1,True)
        desired=mean*(1.-stage*(1.-p['drive']))+p['mix']*(drive-mean)
        desired=desired-S*(p['damping']*gyro).clamp(-2.8,2.8)/5.
        wheels=old[:,12:]+p['wheel']*(desired-old[:,12:])
        if self.drive_ramp is not None:
            wheels=self.drive_ramp(obs,wheels)
        y=torch.cat((legs,wheels),1)
        if self.support is not None:
            measured=obs
            if self.pad is not None:
                measured,stage_age,expired=self.pad.clock(obs)
            carry,assisted=self.support(measured,base,known,actual)
            if self.pad is not None:
                carry=carry&(~expired)
            if self.grip is not None:
                assisted=self.grip(obs,assisted,None)
                if self.pad is not None:
                    assisted=self.pad(obs,assisted,stage_age,None)
            y=torch.where(use,y,assisted)
            use=use|carry
        if self.rolling is not None:
            carry,assisted=self.rolling(obs,base,known,actual)
            if self.prefer_roll:
                # A rolling stance can cross the measured hip threshold of
                # a sidestep. Prefer a confirmed straight-roll entry in
                # the overlap. Require both the compact history and the
                # exact front/rear equality of the two left wheel targets.
                straight=known&carry&course_wheels(old[:,12:]*5.)
                use=use&(~straight)
            y=torch.where(use,y,assisted)
            use=use|carry
        if self.crest is not None:
            tail,after=self.crest(obs if self.pad is None else measured,base)
            if self.grip is not None:
                _,age=self.crest.read(after)
                scale=smooth((self.crest.length-age)/21.)
                after=self.grip(obs,after,scale)
                if self.pad is not None:
                    after=self.pad(obs,after,age,scale)
            y=torch.where(use,y,after)
            use=use|tail
        return use,torch.where(use,y,prior)


class CoreRecovery(nn.Module):
    """Select a damper only when both the measured support and history agree.

    During the opening phase store the quarter-grid signature in every
    leg command. In the transition sample use three quarters. Each offset
    changes the target by at most 0.25 / LEG_GRID radians times leg scale.
    The pad and its exit use independent clocks, both of bounded duration.
    """
    def __init__(self,values=None):
        super().__init__()
        q=dict(values or {})
        switch=q.pop('centered',None)
        self.main=LegRecovery(q)
        self.transfer=None
        if switch is not None:
            if set(switch)!=set(('law','side','width','speed')):raise ValueError('Unknown transition selector')
            rule=[float(switch[k])for k in ('side','width','speed')]
            if not(-.032<=rule[0]<=.021 and .093<=rule[1]<=.176 and .012<=rule[2]<=.078):
                raise ValueError('Selector outside measured range')
            self.register_buffer('rule',torch.tensor([rule],dtype=torch.float32))
            self.register_buffer('exit_prefix',torch.tensor([[.75,.75,.25,.25]]))
            self.register_buffer('retained_turn',torch.tensor([[3.,1.,2.,3.]]))
            # Stride uses arc_pattern during the opening of a pure turn.
            # It switches to turn_pattern at the end of the entry ramp.
            self.register_buffer('opening_turn',torch.tensor([[1.,2.,3.,1.]]))
            self.transfer=LegRecovery(switch['law'])
            if self.transfer.pad is None or self.main.pad is not None:
                raise ValueError('A bounded damper must follow a conventional recovery')

    def specification(self):
        q=self.main.specification()
        if self.transfer is not None:
            d=dict(zip(('side','width','speed'),self.rule[0].tolist()))
            q['centered']=dict(d,law=self.transfer.specification())
            rebuilt=CoreRecovery(q)
            if not all(torch.equal(t.cpu(),rebuilt.state_dict()[k])for k,t in self.state_dict().items()):
                raise ValueError('Inconsistent recovery re-export')
        return q

    def recognize(self,obs):
        old=obs[:,41:53]
        grid=old*LEG_GRID
        frac=grid-grid.floor()
        start=(frac==0.).all(1,True)
        limit,camber,speed=self.rule.split(1,dim=1)
        measured=obs[:,9:21:3]
        tilt=measured.mean(1,True)
        closed=.05+(measured*self.main.side).mean(1,True)
        drive=(-.405*obs[:,53:]).mean(1,True).abs()
        hips=grid[:,::3]
        prefix=hips-4.*(hips*.25).floor()
        turning=(prefix==self.retained_turn).all(1,True)
        turning=turning|(prefix==self.opening_turn).all(1,True)
        entry=start&(~turning)&(tilt>=limit)&(closed>=camber)&(drive<=speed)
        entry=entry&(old.abs().amax(1,True)>.04)&(obs[:,6:7]>.42)&(obs[:,6:7]<1.35)
        entry=entry&(obs[:,7:9].abs().sum(1,True)<.065)&(obs[:,5:6]<-.95)
        opening=(frac==.25).all(1,True)
        final=(frac==.75).all(1,True)
        active,_=self.transfer.pad.read(old)
        digits=((frac[:,:8]==.25)|(frac[:,:8]==.75)).all(1,True)
        tail=digits&(frac[:,8:]==self.exit_prefix).all(1,True)
        return opening,final,active,tail,entry

    def decode(self,obs,opening,final,tail):
        old=obs[:,41:53]
        origin=torch.where(opening|final,old-.25/LEG_GRID,old)
        v=old[:,8:]*LEG_GRID
        restored=(v.floor()+self.transfer.crest.signature)/LEG_GRID
        legs=torch.cat([origin[:,:8],torch.where(tail,restored,origin[:,8:])],1)
        return torch.cat([obs[:,:41],legs,obs[:,53:]],1)

    def encode(self,action):
        old=action[:,:12]
        grid=old*LEG_GRID
        frac=grid-grid.floor()
        opening=(frac==0.).all(1,True)
        final=(frac==.5).all(1,True)
        tail=(frac[:,8:]==self.transfer.crest.signature).all(1,True)
        marked=torch.where(opening|final,old+.25/LEG_GRID,old)
        replaced=(grid[:,8:].floor()+self.exit_prefix)/LEG_GRID
        return torch.cat([marked[:,:8],torch.where(tail,replaced,marked[:,8:]),action[:,12:]],1)

    def forward(self,obs,base,prior):
        use,primary=self.main(obs,base,prior)
        if self.transfer is None:return use,primary
        opening,final,active,tail,entry=self.recognize(obs)
        take=entry|opening|active|final|tail
        measured=self.decode(obs,opening,final,tail)
        used,result=self.transfer(measured,base,prior)
        marked=self.encode(result)
        secondary=torch.where(used,marked,prior)
        return (take&used)|((~take)&use),torch.where(take,secondary,primary)


LIMITS={
    'knee':(0.,.9),'hip':(0.,.89),'bias':(-.028,.028),'lean':(-.033,.033),
    'knee_cap':(.0,16.),'hip_cap':(.0,18.),'kd':(0.,1.35),'share':(-.36,.75),
    'fold':(.0,.94),'damp':(0.,.46),'slew':(0.,.39),'limit':(.001,.089),
    'opening':(0.,1.),'exit':(0.,1.),'loaded':(0.,1.),'roll':(-.036,.036),
    'pitch':(-.04,.04),'pace':(-.18,.18),'guard':(.08,.34),'late':(.0,1.)
}
MODES=('rolling','lateral','turn')

# Optional second correction. The published SDK observation stores leg
# velocity scaled by 0.05, and target leg offsets with
# the scale used below. Estimate motor effort from that observation. The
# model receives neither contact measurements nor simulated torques.
RELIEF={
    'front':(0.,.73),'rear':(0.,.72),'right':(0.,.72),'opposite':(-.23,.6),
    'arm':(0.,.81),'fr_wheel':(0.,.69),'fold':(-.22,.9),'damping':(.14,1.12),
    'wheel_threshold':(.0,2.8),'wheel_bound':(.018,.58),
    'leg_threshold':(.0,7.9),'leg_bound':(.002,.058),
    'frontal_roll':(-.02,.02),'pitch_rate':(-.02,.02),
    'rear_push':(-.017,.017),'lean':(-.017,.017),'braking':(.0,1.),
    'start':(0.,1.),'cruise':(0.,1.),'duration':(12.,94.),'guard':(.118,.313)
}

class Relief(nn.Module):
    def __init__(self,modes):
        super().__init__()
        if set(modes)!=set(MODES):raise ValueError('Missing relief row')
        rows=[]
        for k in MODES:
            item=modes[k]
            if set(item)!=set(RELIEF) or not all(lo<=item[n]<=hi for n,(lo,hi)in RELIEF.items()):
                raise ValueError('Invalid actuator relief settings')
            rows.append([item[n]for n in RELIEF])
        self.register_buffer('coeff',torch.tensor(rows,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor([[.125,.25,.25]*4]))
        self.register_buffer('fl',torch.tensor([[1.,0.,0.,0.]]))
        self.register_buffer('fr',torch.tensor([[0.,1.,0.,0.]]))
        self.register_buffer('hl',torch.tensor([[0.,0.,1.,0.]]))
        self.register_buffer('hr',torch.tensor([[0.,0.,0.,1.]]))

    def specification(self):
        return {k:dict(zip(RELIEF,self.coeff[i].cpu().tolist()))for i,k in enumerate(MODES)}

    def forward(self,obs,output,roll,step,age,fade,speed_gate,tilt):
        v=torch.where(roll,self.coeff[0:1],torch.where(step,self.coeff[1:2],self.coeff[2:3]))
        p=dict(zip(RELIEF,v.split(1,dim=1)))
        # Blend smoothly through the initial acceleration phase. The
        # strength goes to zero on steep terrain or at a clock boundary.
        a=smooth((age-p['duration']+10.)/20.)
        level=(p['start']*(1.-a)+p['cruise']*a)*speed_gate*fade
        slope=p['guard'].square()
        gain=level*smooth((slope-tilt)/(.83*slope))
        def soft(x,limit):
            return x.sign()*(x.abs()-limit).clamp_min(0.)
        def bound(x,cap):
            return torch.minimum(cap,torch.maximum(-cap,x))
        legs=output[:,:12]
        q=legs*self.scale-obs[:,9:21]-.5*p['damping']*obs[:,25:37]
        effort=soft(q,p['leg_threshold']/80.)
        # Spread support across the diagonal. These values are small
        # offsets in joint radians. Keep each encoded clock unchanged.
        gx=(obs[:,:1]*4.).clamp(-1.,1.)
        gy=(obs[:,1:2]*4.).clamp(-1.,1.)
        front=self.fl+self.fr
        rear=self.hl+self.hr
        hip=-p['arm']*effort[:,::3]*(front+.24*rear)+p['lean']*(self.fl-self.fr)
        knee=-effort[:,2::3]*(p['front']*self.fl+p['right']*self.fr+p['rear']*rear)
        knee=knee+(p['frontal_roll']*gx+p['pitch_rate']*gy)*self.fl+p['rear_push']*rear
        femur=-p['fold']*knee
        dl=torch.stack([hip,femur,knee],dim=2).flatten(1)
        delta=gain*bound(dl,p['leg_bound'])
        legs=legs+(delta*LEG_GRID/self.scale).round()/LEG_GRID
        # Wheel damping is 0.8, with velocity targets scaled by five.
        # Work in target units and treat opposing effort separately.
        wheels=output[:,12:]
        error=4.*obs[:,37:41]-wheels
        slip=soft(error,p['wheel_threshold']/4.)
        active=torch.where(wheels*error>0.,p['braking'],torch.ones_like(wheels))
        adjust=p['fr_wheel']*self.fr+p['opposite']*(self.fl+.35*rear)
        dw=gain*bound(active*adjust*slip,p['wheel_bound'])
        return torch.cat((legs,wheels+dw),dim=1)


class Distribution(nn.Module):
    def __init__(self,values,relief=None):
        super().__init__()
        self.relief=None if relief is None else Relief(relief)
        if set(values)!=set(MODES):raise ValueError('Missing a handover mode')
        rows=[]
        for mode in MODES:
            cfg=values[mode]
            if set(cfg)!=set(LIMITS):raise ValueError('Invalid feedback keys')
            if not all(lo<=cfg[k]<=hi for k,(lo,hi)in LIMITS.items()):
                raise ValueError('Distribution coefficients outside bounds')
            rows.append([cfg[k]for k in LIMITS])
        self.register_buffer('params',torch.tensor(rows,dtype=torch.float32))
        self.register_buffer('marks',torch.tensor([[1.,3.,1.,3.],[1.,1.,3.,3.],[3.,3.,1.,1.],[3.,1.,3.,1.]]))
        self.register_buffer('scale',torch.tensor([[.125,.25,.25]*4]))
        self.register_buffer('left',torch.tensor([[1.,0.,0.,0.]]))
        self.register_buffer('neighbour',torch.tensor([[0.,.60,.27,.13]]))
        self.register_buffer('clock_bits',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.]]))

    def specification(self):
        return {mode:dict(zip(LIMITS,self.params[i].cpu().tolist()))for i,mode in enumerate(MODES)}

    def forward(self,obs,output,used):
        goals=output[:,:12]
        code=goals*LEG_GRID
        frac=(code-code.floor())*4.
        pattern=(frac[:,None,8:]==self.marks[None,:]).all(2)
        roll,step,end,crest=pattern.split(1,dim=1)
        number=frac[:,:8]
        encoded=((number==1.)|(number==3.)).all(1,True)
        age=(((number-1.)*.5)*self.clock_bits).sum(1,True)
        support=(frac==2.).all(1,True)
        forward=obs[:,6:7]
        moving=(forward>.42)&(forward<1.35)&(obs[:,7:9].abs().sum(1,True)<.08)
        allowed=used&moving&(obs[:,5:6]<-.91)&(support|(encoded&(roll|step|end|crest)))
        values=torch.where(roll,self.params[0:1],
                          torch.where(step|end,self.params[1:2],self.params[2:3]))
        p=dict(zip(LIMITS,values.split(1,dim=1)))
        # Fade before the last marked frame. The conventional unclocked
        # half-step ends only when the wheel contact has settled.
        cap=torch.where(roll,age*0.+157.,torch.where(step,age*0.+112.,age*0.+122.))
        fade=torch.where(support,torch.ones_like(age),smooth((cap-age)/14.))
        level=smooth((age-33.)/28.)
        strength=torch.where(end|crest,p['exit'],p['opening'])
        strength=strength*(1.-p['late']*level)*fade
        speed_gate=smooth((forward-.42)/.19)*smooth((1.35-forward)/.19)
        tilt=obs[:,3:5].square().sum(1,True)
        slope=p['guard'].square()
        attitude=smooth((slope-tilt)/(.75*slope))
        lag=smooth((forward+1.62*obs[:,37:41].amax(1,True)-.12)/.29)
        gx=(obs[:,:1]*4.).clamp(-1.5,1.5)
        gy=(obs[:,1:2]*4.).clamp(-1.5,1.5)
        weight=smooth((gx.abs()+gy.abs()-.11)/.68)
        event=1.-(1.-lag)*(1.-weight)
        gain=strength*speed_gate*attitude*(1.-p['loaded']*(1.-event))
        # Approximate spring effort above a dead band. Do not use external
        # contact sensors, effort readings or simulator ground truth.
        q=goals*self.scale
        change=q-obs[:,41:53]*self.scale
        estimate=q-obs[:,9:21]-.5*p['kd']*obs[:,25:37]
        def high(x,threshold):
            return x.sign()*(x.abs()-threshold/80.).clamp_min(0.)
        hip=-p['hip']*high(estimate[:,:1],p['hip_cap'])-p['slew']*change[:,:1]+p['lean']
        joint=-p['knee']*high(estimate[:,2:3],p['knee_cap'])-p['damp']*change[:,2:3]
        joint=joint+p['bias']+p['roll']*gx+p['pitch']*gy
        hip=hip*(self.left+p['share']*self.neighbour)
        knee=joint*(self.left-p['share']*self.neighbour)
        delta=torch.stack([hip,-p['fold']*knee,knee],2).flatten(1)
        bound=p['limit']
        delta=gain*torch.minimum(bound,torch.maximum(-bound,delta))
        # Add whole grid units only. All mode identifiers and the counter
        # are preserved, even when a correction changes the sign of a leg.
        legs=goals+(delta*LEG_GRID/self.scale).round()/LEG_GRID
        wheels=output[:,12:]
        corr=gain*p['pace']*(obs[:,53:57]-wheels).clamp(-.31,.31)
        updated=torch.cat((legs,wheels+corr),1)
        if self.relief is not None:
            updated=self.relief(obs,updated,roll,step|end,age,fade,speed_gate,tilt)
        return torch.where(allowed,updated,output)



# Fixed limits are in physical units, except for dimensionless weights.
EQUALIZE={
    'fl':(0.,.95),'fr':(0.,.95),'hl':(0.,.95),'hr':(0.,.95),
    'threshold':(0.,9.),'damping':(.05,1.2),'limit':(.003,.082),
    'opening':(0.,1.),'slow':(0.,.65),'support':(0.,1.),'crest':(0.,1.),
    'guard':(.055,.32),'floor':(.009,.125),'width':(.015,.113),
    'low':(0.,.98),'rate':(0.,.35),'skew':(-.24,.48),'opposed':(0.,1.),
    'bias':(-.22,.25),'pitch':(-.32,.42),'late':(0.,1.),
}

class Equalize(nn.Module):
    def __init__(self,q):
        super().__init__()
        if set(q)!=set(EQUALIZE):raise ValueError('Missing hip pressure settings')
        if not all(a-1.e-8<=q[k]<=b+1.e-8 for k,(a,b)in EQUALIZE.items()):
            raise ValueError('Out-of-range hip correction')
        self.register_buffer('params',torch.tensor([[q[k]for k in EQUALIZE]],dtype=torch.float32))
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('front',torch.tensor([[1.,1.,-1.,-1.]]))
        self.register_buffer('signature',torch.tensor([[3.,1.,3.,1.]]))
        self.register_buffer('clock_bits',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.]]))

    def specification(self):
        return dict(zip(EQUALIZE,self.params[0].cpu().tolist()))

    def forward(self,obs,original,used):
        p=dict(zip(EQUALIZE,self.params.split(1,dim=1)))
        side=self.side;front=self.front
        grid=original[:,:12]*LEG_GRID
        frac=(grid-grid.floor())*4.
        opening=(frac==0.).all(1,True)
        support=(frac==2.).all(1,True)
        code=frac[:,:8]
        mixed=((code==1.)|(code==3.)).all(1,True)
        crest=mixed&(frac[:,8:]==self.signature).all(1,True)
        age=(((code-1.)*.5)*self.clock_bits).sum(1,True)
        v=obs[:,6:7]
        drive=(v>.42)&(v<1.35)&(obs[:,7:9].abs().sum(1,True)<.065)
        selected=used&drive&(obs[:,5:6]<-.95)&(opening|support|crest)
        fade=smooth((122.-age)/17.)*(1.-p['late']*smooth((age-8.)/33.))
        stage=torch.where(opening,p['opening'],torch.where(support,p['support'],p['crest']*fade))
        pos=obs[:,9:21:3]
        velocity=obs[:,25:37:3]
        prev=obs[:,41:53:3]*.125
        goals=original[:,:12:3]*.125
        # S10 has consecutive leg targets and then four wheel targets.
        # Infer effort from the desired angle, encoder and velocity at 50 Hz.
        diff=goals-pos-.5*p['damping']*velocity
        pressure=diff.sign()*(diff.abs()-p['threshold']/80.).clamp_min(0.)
        pressure=torch.where(diff*side<0.,pressure,p['opposed']*pressure)
        stance=.05+(pos*side).mean(1,True)
        level=p['low']+(1.-p['low'])*smooth((stance-p['floor'])/p['width'])
        slope=p['guard'].square()
        gate=smooth((slope-obs[:,3:5].square().sum(1,True))/(.75*slope))
        gain=stage*level*gate*smooth((v-.42)/.16)*smooth((1.35-v)/.2)
        gains=torch.cat((p['fl'],p['fr'],p['hl'],p['hr']),1)
        demand=-gains*pressure+p['skew']*(pressure*side).mean(1,True)*side
        change=gain*(demand-p['rate']*(goals-prev))
        raw=torch.maximum(-p['limit'],torch.minimum(p['limit'],change))
        # In the opening phase limit the lost progress to a fraction of
        # the measured command increment. This guarantees termination
        # even if all four wheels are fully constrained laterally.
        progress=((prev-goals)*side).mean(1,True)
        inward=(raw*side).mean(1,True).clamp_min(1.e-8)
        fraction=(p['slow']*progress.clamp_min(0.)/inward).clamp_max(1.)
        safe=torch.where(opening,fraction,torch.ones_like(fraction))
        delta=raw*safe
        # Keep the secondary knee and thigh corrections bounded and fade
        # with the same measured tilt. Do not change the wheel commands.
        thigh=(p['bias']*front*delta*side).clamp(-.009,.009)
        knee=(p['pitch']*front*delta*side).clamp(-.014,.014)
        q=torch.stack((delta/.125,thigh/.25,knee/.25),dim=2).flatten(1)
        legs=original[:,:12]+(q*LEG_GRID).round()/LEG_GRID
        updated=torch.cat((legs,original[:,12:]),dim=1)
        return torch.where(selected,updated,original)


SETTLE={
    'enabled':(0.,1.),'fl':(0.,.82),'fr':(0.,.82),'hl':(.0,.67),'hr':(.0,.67),
    'threshold':(.3,13.),'damping':(.05,1.13),'cap':(.003,.113),
    'end':(156.,250.),'ramp':(4.,34.),'fade':(9.,55.),
    'guard':(.053,.247),'speed':(.08,.47),'off':(.01,.69),
    'asymmetry':(.0,.89),'trigger':(.0,11.),'gain':(.09,1.),
}

class Settle(nn.Module):
    def __init__(self,coeff):
        super().__init__()
        if set(coeff)!=set(SETTLE):raise ValueError('Missing settling coefficients')
        if not all(a-1.e-7<=coeff[k]<=b+1.e-7 for k,(a,b)in SETTLE.items()):
            raise ValueError('Invalid settling coefficients')
        if coeff['enabled']not in (0.,1.) or int(coeff['end'])!=coeff['end']:
            raise ValueError('Invalid clock range')
        self.register_buffer('params',torch.tensor([[coeff[k]for k in SETTLE]],dtype=torch.float32))
        self.register_buffer('signature',torch.tensor([[.75,.25,.75,.25]]))
        self.register_buffer('bits',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.]]))
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))

    def specification(self):
        return dict(zip(SETTLE,self.params[0].cpu().tolist()))

    def forward(self,obs,base,unused):
        p=dict(zip(SETTLE,self.params.split(1,dim=1)))
        old=obs[:,41:53]
        marker=old*LEG_GRID
        frac=marker-marker.floor()
        digits=frac[:,:8]
        valid=((digits==.25)|(digits==.75)).all(1,True)&(frac[:,8:]==self.signature).all(1,True)
        age=((digits==.75).float()*self.bits).sum(1,True)
        clock=valid&(age>=122.)&(age<p['end'])
        v=obs[:,6:7]
        command=(v>.42)&(v<1.35)&(obs[:,7:9].abs().sum(1,True)<.065)
        tilt=obs[:,3:5].square().sum(1,True)
        ready=unused&clock&command&(p['enabled']>.5)&(obs[:,5:6]<-.95)&(tilt<.066)
        # At the ordinary exit, require residual pressure in a front hip
        # before writing any new marker. A pause or another gait cancels it.
        measured=obs[:,9:21:3]
        velocity=obs[:,25:37:3]
        estimate=80.*(.125*old[:,::3]-measured-.5*velocity)
        event=estimate[:,:2].abs().amax(1,True)>=p['trigger']
        active=ready&((age>122.)|event)
        phase=smooth((age-121.)/p['ramp'])*smooth((p['end']-age-1.)/p['fade'])
        level=smooth((p['guard'].square()-tilt)/(.72*p['guard'].square()))
        speed=-1.62*obs[:,37:41].mean(1,True)
        rolling=p['off']+(1.-p['off'])*smooth((speed-.075)/p['speed'])
        weight=p['gain']*phase*level*rolling*smooth((v-.42)/.2)*smooth((1.35-v)/.2)
        # Limit the size of the reduction to the smaller of an angle cap
        # and a fraction of the signed PD error. Never reverse its sign.
        goals=.125*base[:,:12:3]
        gap=goals-measured
        error=gap-.5*velocity
        proxy=gap-.5*p['damping']*velocity
        gains=torch.cat((p['fl'],p['fr'],p['hl'],p['hr']),dim=1)
        high=(proxy.abs()-p['threshold']/80.).clamp_min(0.)
        extra=gains*high
        extra=torch.where(proxy*self.side<0.,extra*(1.-p['asymmetry']),extra)
        amount=torch.minimum(p['cap'],torch.minimum(extra,.7*error.abs()))
        correction=-weight*error.sign()*amount*(proxy*error>0.).float()
        leg=torch.stack([correction*8.,correction*0.,correction*0.],dim=2).flatten(1)
        updated=base[:,:12]+leg
        n=((age+1.)/self.bits).floor()
        code=.25+.5*(n-2.*(n*.5).floor())
        signature=torch.cat((code,self.signature.expand_as(old[:,8:12])),1)
        output=((updated*LEG_GRID-signature).round()+signature)/LEG_GRID
        result=torch.cat([output,base[:,12:]],1)
        return active,result


DAMPING={
    'enabled':(0.,1.),'earlier':(0.,1.),'later':(0.,1.),
    'end':(38.,122.),'decay':(9.,30.),'limit':(.007,.108),
    'hip':(0.,.86),'thigh':(0.,.85),'knee':(0.,.85),
    'front':(.2,1.45),'rear':(.1,1.42),'opposed':(.2,1.),
    'threshold':(3.,21.),'hip_threshold':(3.,17.),'blend':(0.,1.),
    'lag':(.02,.36),'omega':(.07,1.17),'guard':(.142,.36),
    'velocity':(.05,1.2),'rate':(0.,.76),'clip':(.018,.21),
}

class Damping(nn.Module):
    def __init__(self,params):
        super().__init__()
        if set(params)!=set(DAMPING):raise ValueError('Missing damping coefficients')
        if not all(lo-1.e-7<=params[k]<=hi+1.e-7 for k,(lo,hi)in DAMPING.items()):
            raise ValueError('Damping exceeds bounds')
        if params['enabled'] not in (0.,1.):raise ValueError('Invalid mode')
        self.register_buffer('params',torch.tensor([[params[k]for k in DAMPING]],dtype=torch.float32))
        self.register_buffer('bits',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.]]))
        self.register_buffer('signature',torch.tensor([[.75,.25,.75,.25]]))
        self.register_buffer('unit',torch.tensor([[.125,.25,.25]*4]))
        self.register_buffer('side',torch.tensor([[1.,0.,0.,-1.,0.,0.]*2]))
        self.register_buffer('front',torch.tensor([[1.]*6+[0.]*6]))

    def specification(self):
        return dict(zip(DAMPING,self.params[0].cpu().tolist()))

    def forward(self,obs,action,used):
        p=dict(zip(DAMPING,self.params.split(1,dim=1)))
        target=action[:,:12]
        z=target*LEG_GRID
        code=z-z.floor()
        half=(code==.5).all(1,True)
        bits=code[:,:8]
        mixed=((bits==.75)|(bits==.25)).all(1,True)
        age=((bits==.75).float()*self.bits).sum(1,True)
        tail=mixed&(code[:,8:]==self.signature).all(1,True)&(age>=1.)&(age<p['end'])
        v=obs[:,6:7]
        forward=(v>.42)&(v<1.35)&(obs[:,7:9].abs().sum(1,True)<.065)
        window=torch.where(half,p['earlier'],p['later']*smooth((p['end']-age)/p['decay']))
        active=used&(p['enabled']>.5)&(obs[:,5:6]<-.91)&(half|tail)&forward
        # A speed deficit on one wheel and high roll or pitch rate are
        # independent events. No location, height or time-of-impact label.
        w=-1.62*obs[:,37:41]
        lag=smooth((v-w.amin(1,True)-p['lag'])/.31)
        gyro=obs[:,:2].abs().amax(1,True)*4.
        moving=smooth((gyro-p['omega'])/.78)
        hit=1.-(1.-lag)*(1.-moving)
        tilt=obs[:,3:5].square().sum(1,True)
        level=smooth((p['guard'].square()-tilt)/(.65*p['guard'].square()))
        weight=window*level*(p['blend']+(1.-p['blend'])*hit)
        weight=weight*smooth((v-.42)/.17)*smooth((1.35-v)/.22)
        gap=target*self.unit-obs[:,9:21]
        velocity=obs[:,25:37]
        # SDK leg velocity is scaled by 0.05. The reference gains are
        # kp=80 and kd=2. Limit unloading against the signed PD residual.
        residual=gap-.5*velocity
        proxy=gap-.5*p['velocity']*velocity
        threshold=torch.where(self.side==0.,p['threshold'],p['hip_threshold'])
        high=(proxy.abs()-threshold/80.).clamp_min(0.)
        demand=torch.cat([p['hip'],p['thigh'],p['knee']]*4,dim=1)
        demand=demand*(self.front*p['front']+(1.-self.front)*p['rear'])
        demand=torch.where(proxy*self.side<0.,demand*p['opposed'],demand)
        previous=(target-obs[:,41:53])*self.unit
        change=(previous*residual.sign()).clamp_min(0.)
        raw=demand*high*(residual*proxy>0.).float()+p['rate']*torch.minimum(change,p['clip'])
        size=weight*torch.minimum(p['limit'],torch.minimum(.72*residual.abs(),raw))
        # Quantize toward zero and translate by integer multiples of the
        # marker grid. This cannot reverse the transient effort.
        steps=(size*(LEG_GRID/self.unit)).floor()
        update=target-residual.sign()*steps/LEG_GRID
        result=torch.cat([update,action[:,12:]],1)
        return torch.where(active,result,action)

class Recovery(CoreRecovery):
    def __init__(self,values=None):
        source=dict(values or {})
        damping=source.pop('soften',None)
        extension=source.pop('settle',None)
        pressure=source.pop('equalize',None)
        relief=source.pop('relief',None)
        balance=source.pop('distribution',None)
        if relief is not None and balance is None:raise ValueError('Missing distribution stage')
        super().__init__(source)
        self.distribution=None if balance is None else Distribution(balance,relief)
        self.equalize=None if pressure is None else Equalize(pressure)
        self.settle=None if extension is None else Settle(extension)
        self.damping=None if damping is None else Damping(damping)

    def specification(self):
        q=self.main.specification()
        if self.transfer is not None:
            rule=dict(zip(('side','width','speed'),self.rule[0].cpu().tolist()))
            q['centered']=dict(rule,law=self.transfer.specification())
        if self.distribution is not None:q['distribution']=self.distribution.specification()
        if self.distribution is not None and self.distribution.relief is not None:
            q['relief']=self.distribution.relief.specification()
        if self.equalize is not None:q['equalize']=self.equalize.specification()
        if self.settle is not None:q['settle']=self.settle.specification()
        if self.damping is not None:q['soften']=self.damping.specification()
        rebuilt=Recovery(q)
        if not all(torch.equal(v.cpu(),rebuilt.state_dict()[k])for k,v in self.state_dict().items()):
            raise ValueError('Recovery parameters changed during export')
        return q

    def forward(self,obs,base,prior):
        used,result=super().forward(obs,base,prior)
        if self.distribution is not None:result=self.distribution(obs,result,used)
        if self.equalize is not None:result=self.equalize(obs,result,used)
        if self.damping is not None:result=self.damping(obs,result,used)
        if self.settle is not None:
            choose,new=self.settle(obs,base,~used)
            result=torch.where(choose,new,result)
            used=used|choose
        return used,result
