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
        self.lateral=False
        self.register_buffer('travel',torch.tensor([[1.,1.,3.,3.]]),persistent=False)
        self.register_buffer('tail',torch.tensor([[3.,3.,1.,1.]]),persistent=False)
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
        if self.lateral:
            # Encoded by CoreRecovery.encode. The first two signatures
            # are disjoint from crest, normal support and straight roll.
            opening=(frac==1.).all(1,True)
            support=(frac==3.).all(1,True)
            padded=(frac[:,8:]==self.travel).all(1,True)
            finished=(frac[:,8:]==self.tail).all(1,True)
            crest=mixed&(padded|finished)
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

# Corrections below are restricted to the already marked acceleration
# after lateral travel. Hip pressure uses the observed servo state. The
# gait and wheels are unmodified outside the marked transition.
IMPACT={
    'wheel_gain':(0.,.89,0.),'wheel_free':(.0,.37,.088),'wheel_cap':(.04,.51,.28),
    'wheel_left':(.0,1.,.36),'wheel_back':(.0,.75,.21),
    'wheel_push':(.0,1.,.67),'wheel_entry':(.0,1.,.26),
    'link':(.0,.76,0.),'link_threshold':(.1,9.,4.4),'link_cap':(.002,.112,.044),
    'link_back':(.0,1.,.26),'link_left':(.0,1.,.31),'link_bend':(-.85,1.32,.17),
    'link_entry':(.0,1.,.49),'link_gain':(.0,1.,.64),
    'sag_l':(-.094,.11,0.),'sag_r':(-.094,.11,0.),'bend_l':(-.13,.13,0.),
    'stop_gain':(.0,.85,0.),'stop_start':(.08,.66,.27),'stop_max':(.05,.43,.176),
    'coast':(0.,.8,0.),'drag':(0.,.87,0.),'block':(0.,.91,0.),
    'follow':(0.,1.,.5),'diff':(0.,.37,.08),'right':(.22,1.,.57),
    'cut':(.03,.67,.24),'sustain':(0.,1.,.7),
    'vault':(0.,1.,0.),'fast':(0.,.92,0.),'top':(-.02,.28,.1),
    'grounded':(0.,.82,0.),'bridge':(0.,1.,.48),'belt':(.04,.45,.21),
    'thigh':(0.,.68,0.),'shank':(0.,.68,0.),'pain':(.0,8.,4.45),
    'joint':(.003,.085,.036),'clamp':(.04,.95,.29),
    'load':(0.,.95,0.),'threshold':(0.,9.,.65),'rear':(0.,1.,.25),
    'left':(0.,1.6,1.),'cap':(.003,.105,.065),'open':(0.,.9,.32),
    'front':(-.75,1.,0.),'hind':(-.75,1.,0.),'leg':(-.55,1.,0.),
    'crest':(.0,1.,.6),'release':(.03,.39,.24),'ground':(.0,1.,.0),
    'wake':(-.04,.26,.029),'span':(.025,.31,.14),'lead':(-.14,.18,.055),
    'tuck':(-.135,.19,0.),'spread':(-.09,.15,0.),'back':(-.09,.15,0.),
    'brake_f':(-.12,.255,0.),'brake_h':(-.12,.255,0.),
    'arm':(0.,.77,0.),'hip_limit':(.02,.38,.102),'body':(-.09,.09,0.)
}

# Bound additional corrections after the stance marker is confirmed.
# Support is the approach. Crest is the period after the initial lift.
IMPACT.update({
    'buffer':(0.,1.,0.),'rolling':(0.,.76,0.),'wheel_at':(.018,.89,.25),
    'wheel_lim':(.025,.52,.17),'rear_drive':(.0,1.,.23),'rolling_left':(.04,1.,.31),
    'landing':(0.,1.,.27),'push':(.0,1.,.46),'reach':(0.,1.,.64),
    'offset':(-.094,.19,.067),'reaction':(.012,.28,.079),
    'hipx':(0.,.51,0.),'hipy':(.0,.53,0.),'knee':(.0,.43,0.),
    'motor_at':(.41,10.,3.2),'motor_lim':(.004,.071,.034),
    'leg_left':(0.,1.,.36),'leg_back':(0.,1.,.2),
    'sway_damp':(-.027,.029,0.),'angle_gain':(-.18,.24,0.),
    'angular_gain':(-.038,.049,0.),'crouch_front':(-.074,.069,0.),
    'crouch_rear':(-.069,.074,0.),'return_leg':(.0,.54,0.),
    'return_hub':(.0,.47,0.),'return_age':(.0,56.,17.)})
# Front axle pressure when the support marker transfers to the exit.
# A zero activation leaves all pre-existing policies unchanged.
IMPACT.update({
    'catch':(0.,1.,0.),'catch_min':(.0,16.,5.6),'catch_span':(.012,.16,.09),
    'catch_axial':(0.,.86,.35),'catch_knee':(0.,.67,.19),'catch_pitch':(0.,.56,.09),
    'catch_left':(0.,1.,.3),'catch_right':(0.,1.,.31),'catch_rear':(0.,.56,.05),
    'catch_start':(.0,94.,61.),'catch_ramp':(4.,43.,16.),'catch_tail':(5.,33.,9.),
    'catch_level':(0.,1.,.7),'catch_limit':(.105,.453,.29),'catch_early':(0.,1.,0.),
    'catch_bias':(-.031,.037,.0),'catch_bank':(-.047,.044,0.),
    'catch_hub':(0.,.58,.0),'catch_gate':(.03,.84,.17)})
IMPACT.update({
    'exit_gain':(0.,1.,0.),'exit_end':(156.,250.,240.),'exit_ramp':(5.,38.,15.),
    'exit_fade':(8.,58.,31.),'exit_tilt':(.087,.48,.3),'exit_pitch':(.0,.29,.074),
    'exit_arm':(.0,.92,.43),'exit_knee':(.0,.86,.32),'exit_thigh':(.0,.86,.08),
    'exit_left':(.0,1.,.03),'exit_right':(.0,1.,.11),'exit_rear':(.0,.83,.03),
    'exit_threshold':(.0,14.,4.),'exit_start':(.0,12.,2.),'exit_range':(.009,.103,.054),
    'exit_slew':(.0,.56,.0),'exit_foot':(-.61,.44,-.36),
    'exit_coast':(.0,.73,.21),'exit_slip':(.015,.86,.17),'exit_gate':(.0,1.,.24),
    'exit_rate':(.019,.29,.061),'exit_side':(.0,1.,.71),
})

# Adjust support during the crest of the lateral-to-forward recovery.
# All entries default to the unmodified recovery. No extra SDK state.
IMPACT.update({
    'pad_gain':(0.,1.,0.),'pad_knee':(0.,1.1,.44),'pad_thigh':(-1.34,.86,-.5),
    'pad_shift':(-.077,.067,0.),'pad_bend':(-.084,.086,0.),'pad_level':(-.088,.081,0.),
    'pad_tilt':(0.,.29,.10),'pad_damp':(-.24,.43,.0),'pad_clear':(.024,.156,.086),
    'pad_first':(0.,65.,17.),'pad_ramp':(3.,36.,14.),'pad_end':(68.,127.,121.),
    'pad_limit':(1.1,22.,8.),'pad_threshold':(.04,1.,.18),'pad_wheel':(.0,1.,.0),
    'pad_right':(-.23,.81,.07),'pad_back':(-.6,.49,0.),'pad_roll':(-.14,.16,.0),
    'pad_fade':(5.,30.,10.),'pad_floor':(.0,1.,.54),'pad_width':(.01,.149,.04),
    'pad_twist':(-.064,.064,.0),'pad_sag':(-.082,.083,.0)
})

# Match the knee posture before the rising wheel bears weight. Set
# gains to zero for an unmodified controller. All values use SI units
# except for the event times expressed in 20 ms policy intervals.
IMPACT.update({
    'reach_gain':(0.,1.,0.),'reach_angle':(.65,1.19,.91),
    'reach_start':(-15.,68.,4.),'reach_end':(38.,122.,94.),
    'reach_ramp':(4.,38.,19.),'reach_exit':(7.,37.,17.),
    'reach_compliance':(-.76,.93,.34),'reach_bias':(-.054,.049,0.),
    'reach_cap':(.011,.12,.068),'reach_ratio':(-1.24,.25,-.50),
    'reach_right':(-.61,1.44,.54),'reach_rear':(-1.36,1.29,0.),
    'reach_rate':(-.074,.15,.026),'reach_lift':(-.33,1.,.0),
    'reach_turn':(-.73,.48,.0),'reach_guard':(.0,1.,.23),
    'reach_threshold':(1.,22.,9.2),'reach_axle':(-.037,.044,.0),
    'extend_gain':(0.,1.,0.),'extend_width':(.012,.091,.046),
    'extend_angle':(-.29,.28,-.048),'extend_ratio':(-.5,.79,.12),
    'extend_brake':(-.53,.88,.57),'extend_threshold':(.8,15.,6.),
    'extend_end':(148.,249.,223.),'extend_fade':(8.,53.,33.),
    'extend_slew':(-.49,.65,0.),'extend_left':(-.63,.64,0.)
})

# The shoulder and knee unload at different points in a stair cycle.
# Condition the change on both the encoded handover and the measured
# joint error. No change to any other command or to unmarked motion.
IMPACT.update({
    'carry_gain':(0.,1.,0.),'carry_min':(.1,9.,1.35),'carry_span':(.012,.119,.081),
    'carry_axle':(-.49,1.34,.64),'carry_follow':(-.53,.91,.19),
    'carry_length':(-.74,1.47,.61),'carry_knee':(-.93,.25,-.44),
    'carry_angle':(-.096,.095,.0),'carry_roll':(-.051,.042,.0),
    'carry_back':(-1.04,.88,.02),'carry_cross':(-1.37,.91,-.48),
    'carry_wake':(-.004,.185,.087),'carry_floor':(.0,1.,.26),
    'carry_bias':(-.062,.063,.0),'carry_steer':(-.16,.16,.0),
    'carry_width':(-.036,.037,.0),'carry_sync':(-.61,.68,.0),
    'bias_gain':(0.,1.,0.),'bias_start':(-9.,61.,9.),
    'bias_ramp':(6.,44.,21.),'bias_end':(54.,122.,104.),'bias_fade':(9.,45.,24.),
    'bias_fold':(-.129,.108,-.018),'bias_front':(-.084,.083,.0),
    'bias_other':(-.74,1.5,.02),'bias_return':(-.47,1.,.3),'bias_back':(-1.34,.83,.0),
    'bias_move':(-.103,.11,.0),'bias_arm':(-.046,.041,.0),
    'bias_react':(-.64,1.32,.57),'bias_clamp':(.015,.12,.082),
    'bias_max':(.72,1.48,1.),'bias_load':(.12,13.,5.3),
    'bias_change':(-.35,1.42,.17),'bias_ratio':(-1.28,.33,-.66),
    'bias_speed':(-.079,.127,.01),'bias_offset':(-.79,1.08,.0),
    'bias_bank':(-.077,.085,.0),'bias_widen':(-.056,.045,.0),
    'bias_wheel':(-.51,.86,.0),
    # When the turn into a forward command is complete, reduce wheel
    # under-run only while the measured rotation follows the request.
    'return_gain':(0.,1.,0.),'return_level':(-.051,.081,.0),
    'return_grade':(-.088,.115,.0),'return_front':(-.45,1.55,1.),
    'return_rear':(-.45,1.55,1.),'return_hold':(.0,1.,.74),
    'return_slip':(.07,.47,.27),'return_min':(.0,.76,.16),
    'return_short':(.0,.95,.51),'return_mix':(.0,1.,.59),
    'return_limit':(.018,.117,.077),'return_stay':(.0,1.,.36),
    'return_slope':(.028,.193,.128),'return_yaw':(.0,.56,.12),
    'return_range':(.0,.22,.093)
})

class Impact(nn.Module):
    """Reduce standing pressure and wheel overdrive as the body pitches up."""
    def __init__(self,values,turn=False):
        super().__init__()
        self.turn=turn
        if turn:self.register_buffer('turn_exit',torch.tensor([[.75,.25,.75,.25]]))
        if set(values)-set(IMPACT):raise ValueError('Invalid impact coefficient')
        coeff=[values.get(k,c) for k,(_,_,c) in IMPACT.items()]
        if not all(a-1.e-7<=v<=b+1.e-7 for v,(a,b,_)in zip(coeff,IMPACT.values())):
            raise ValueError('Impact settings outside limits')
        self.register_buffer('params',torch.tensor([coeff],dtype=torch.float32))
        self.register_buffer('s',torch.tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('f',torch.tensor([[1.,1.,0.,0.]]))
        self.register_buffer('units',torch.tensor([[.125,.25,.25]*4]))
        self.register_buffer('travel',torch.tensor([[.25,.25,.75,.75]]))
        self.register_buffer('exit',torch.tensor([[.75,.75,.25,.25]]))
        self.register_buffer('bits',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.]]))

    def specification(self):
        return dict(zip(IMPACT,self.params[0].cpu().tolist()))

    def forward(self,obs,action,base,used):
        p=dict(zip(IMPACT,self.params.split(1,dim=1)))
        leg=action[:,:12]
        code=leg*LEG_GRID
        u=code-code.floor()
        opening=(u==.25).all(1,True)
        final=(u==.75).all(1,True)
        valid=((u[:,:8]==.25)|(u[:,:8]==.75)).all(1,True)
        support=valid&(u[:,8:]==self.travel).all(1,True)
        crest=valid&(u[:,8:]==self.exit).all(1,True)
        if self.turn:
            # A separate pressure schedule for the already recognized
            # compact opening, the half-grid support and its exit. Leave
            # the rolling and lateral codes untouched.
            opening=(u==0.).all(1,True)
            support=(u==.5).all(1,True)
            crest=valid&(u[:,8:]==self.turn_exit).all(1,True)
            final=support
        age=((u[:,:8]==.75).float()*self.bits).sum(1,True)
        v=obs[:,6:7]
        # Keep the initial return to the factory controller unchanged.
        # Act only after the preceding observation confirms the handover.
        active=used&(~opening)&(support|final|crest)&(obs[:,5:6]<-.91)
        active=active&(v>.42)&(v<1.35)&(obs[:,7:9].abs().sum(1,True)<.065)
        phase=torch.where(crest,p['crest']*smooth((122.-age)/20.),torch.ones_like(age))
        taper=smooth((v-.42)/.18)*smooth((1.35-v)/.24)
        power=phase*taper
        # Tilt and angular velocity predict ascent. As pressure falls,
        # remove the correction and restore normal obstacle authority.
        lifting=-obs[:,3:4]-p['lead']*4.*obs[:,1:2]
        rise=smooth((lifting-p['wake'])/p['span'])
        event=torch.where(opening,torch.zeros_like(rise),power*(p['ground']+(1.-p['ground'])*rise))
        f=self.f;s=self.s
        wheel=action[:,12:]
        wf=f*p['front']+(1.-f)*p['hind']
        brake=f*p['brake_f']+(1.-f)*p['brake_h']
        forward=-.405*wheel
        dw=wf*(-.405*base[:,12:]-forward)-brake
        dw=event*dw.clamp(-.29,.28)
        dw=torch.maximum(dw,-forward.clamp_min(0.))
        # Limit the high-load abduction error, respecting actual velocity
        # and the sign of the current PD demand. During the opening phase
        # at least 55 percent of the net opening increment must remain.
        goals=.125*leg[:,::3]
        gap=goals-obs[:,9:21:3]-.5*obs[:,25:37:3]
        amp=(gap.abs()-p['threshold']/80.).clamp_min(0.)
        side=(1.+s)*.5*p['left']+(1.-s)*.5
        strength=side*(f+(1.-f)*p['rear'])*p['load']
        load=gap.sign()*torch.minimum(p['cap'],torch.minimum(.82*gap.abs(),amp*strength))
        tilt=obs[:,3:5].square().sum(1,True)
        level=smooth((p['release'].square()-tilt)/(.74*p['release'].square()))
        effort=power*level*torch.where(opening,p['open'],torch.ones_like(v))
        hip=-load*effort
        move=((.125*obs[:,41:53:3]-goals)*s).mean(1,True)
        debt=(hip*s).mean(1,True).clamp_min(1.e-8)
        part=(.45*move.clamp_min(0.)/debt).clamp_max(1.)
        hip=torch.where(opening,hip*part,hip)
        # Maintain a recoverable track width and control the peak of
        # the lift with limited front flexion and rear extension.
        width=s*goals+.05
        hip=hip+event*s*(f*p['spread']+(1.-f)*p['back'])
        hip=hip+event*s*p['arm']*(-p['hip_limit']-width).clamp(0.,.39)*f
        bend=event*(f*p['tuck']+(1.-f)*p['body'])
        terms=torch.stack([hip.clamp(-.135,.135),-.5*bend,bend],2).flatten(1)
        step=event*p['leg']*(base[:,:12]-leg)
        update=(terms/self.units+step.clamp(-.44,.44))
        adjusted=leg+(update*LEG_GRID).round()/LEG_GRID
        # Reduce the pressure spike at initial wheel pickup. Use only
        # the measured wheel rates and the command before this filter.
        # Preserve drive in deep contact on the rear axle. Attenuate a
        # second forward burst when the front wheels have already risen.
        command=forward+dw
        measured=-1.62*obs[:,37:41]
        gate=torch.where(opening,p['coast'],p['drag']+(p['block']-p['drag'])*rise)
        gate=gate*(f+(1.-f)*p['follow'])*(.5*(1.-s)+.5*(1.+s)*p['right'])
        excess=(command-measured-p['diff']).clamp_min(0.)
        trim=gate*torch.minimum(p['cut'],excess)
        high=smooth((lifting-p['top'])/.136)
        lower=smooth((-lifting-.014)/.091)
        moving=smooth((measured-v-.065)/.47)
        overdrive=(command-v-p['belt']).clamp(0.,1.05)
        loose=high*p['vault']+lower*p['grounded']
        restrict=(loose+p['fast']*moving).clamp(0.,1.)
        rate=restrict*overdrive*(f+(1.-f)*p['bridge'])
        speed_cut=(trim+rate).clamp(0.,.73)
        change=power*speed_cut*torch.where(crest,p['sustain'],torch.ones_like(power))
        dw=dw-torch.minimum(change,command.clamp_min(0.))
        # In the flat portion, scale the sagittal error on the loaded
        # front leg. Preserve abduction and the encoded command history.
        tilt_gain=power*(1.-rise*(1.-p['clamp']))
        gain=tilt_gain*(f+(1.-f)*p['follow'])
        force_step=leg*self.units-obs[:,9:21]-.5*obs[:,25:37]
        def relax(gap,mode):
            amp=(gap.abs()-p['pain']/80.).clamp_min(0.)
            return -gap.sign()*gain*torch.minimum(p['joint'],mode*amp)
        pull=relax(force_step[:,1::3],p['thigh'])
        shin=relax(force_step[:,2::3],p['shank'])
        off=torch.stack([torch.zeros_like(hip),pull,shin],2).flatten(1)
        adjusted=adjusted+(off*(LEG_GRID/self.units)).round()/LEG_GRID
        # The right front wheel and thigh absorb a large part of the
        # first impact. Bound both braking and driving torque using
        # the current servo gap, including motion during wheel lift.
        wish=forward+dw
        consumed=wish-measured
        released=consumed.sign()*(consumed.abs()-p['wheel_free']).clamp_min(0.)
        release_limit=torch.minimum(released.abs(),p['wheel_cap'])
        w_pair=(f+(1.-f)*p['wheel_back'])*(.5*(1.-s)+.5*(1.+s)*p['wheel_left'])
        ramp=torch.where(opening,p['wheel_entry'],1.-(1.-p['wheel_push'])*rise)
        adjust=p['wheel_gain']*ramp*w_pair*consumed.sign()*release_limit
        # Maintain a minimum amount of drive when the wheels engage
        # together. No reverse target is introduced by the filter.
        stuck=smooth((consumed.amin(1,True)-p['stop_start'])/.31)
        boost=p['stop_gain']*(1.-stuck)*(1.-rise)*f
        adjust=adjust+boost*torch.minimum(p['stop_max'],(consumed-.012).clamp_min(0.))
        use_speed=power*adjust.clamp(-.21,.41)
        demand_change=torch.minimum(wish.clamp_min(0.),use_speed.clamp_min(0.))
        demand_change=demand_change+torch.maximum(use_speed.clamp_max(0.),(wish-1.33).clamp_max(0.))
        dw=dw-demand_change
        # Independently distribute the remaining thigh and knee effort
        # on the two sides. Use the period after the opening to shift
        # some vertical support in double contact.
        refreshed=adjusted*self.units-obs[:,9:21]-.5*obs[:,25:37]
        thigh=refreshed[:,1::3]
        surplus=(thigh.abs()-p['link_threshold']/80.).clamp_min(0.)
        amount=(surplus*p['link']).clamp_max(.093)
        permitted=torch.minimum(amount,p['link_cap'])
        share=(f+(1.-f)*p['link_back'])*(.5*(1.-s)+.5*(1.+s)*p['link_left'])
        activation=torch.where(opening,p['link_entry'],1.-(1.-p['link_gain'])*rise)
        relax=-power*activation*share*thigh.sign()*permitted
        pulse=torch.where(opening,torch.zeros_like(power),power*(.18+.82*rise))
        lift=pulse*(f*(.5*(1.+s)*p['sag_l']+.5*(1.-s)*p['sag_r'])+(1.-f)*.5*(1.+s)*p['bend_l'])
        change=torch.stack([torch.zeros_like(thigh),relax-.5*lift,lift+relax*p['link_bend']],2).flatten(1)
        adjusted=adjusted+(change.clamp(-.091,.091)*(LEG_GRID/self.units)).round()/LEG_GRID
        out=torch.cat([adjusted,wheel-dw/.405],dim=1)
        # Reduce peak demands at initial wheel pickup using only joint
        # readings and the orientation and rates in the current SDK packet.
        # Keep the motion history and both the crest and support markers.
        load_angle=-obs[:,3:4]
        pitch_rate=-4.*obs[:,1:2]
        edge=smooth((load_angle+.047*pitch_rate-p['offset'])/p['reaction'])
        crest_age=torch.where(crest,age,torch.zeros_like(age))
        leaving=smooth((crest_age-p['return_age'])/22.)
        soft=p['buffer']*power
        ground=soft*torch.where(crest,p['landing'],torch.ones_like(power))
        gate_l=ground*(1.-edge*(1.-p['reach']))
        gate_w=ground*(1.-edge*(1.-p['push']))
        # At high pitch the previous controller retains its available drive.
        coupling=f+(1.-f)*p['rear_drive']
        coupling=coupling*(.5*(1.-s)+.5*(1.+s)*p['rolling_left'])
        goal=forward+dw
        residual=goal-measured
        slack=(residual.abs()-p['wheel_at']).clamp_min(0.)
        correction=torch.minimum(residual.abs()*.72,torch.minimum(slack,p['wheel_lim']))
        trim=gate_w*coupling*p['rolling']*residual.sign()*correction
        target=goal-trim
        target=target+soft*leaving*p['return_hub']*(-.405*base[:,12:]-target)
        change=torch.maximum(-goal.clamp_min(0.),(target-goal).clamp(-.29,.19))
        change=torch.minimum(change,(1.39-goal).clamp_min(0.))
        wheel_new=wheel-(dw+change)/.405
        qdiff=self.units*adjusted-obs[:,9:21]-.5*obs[:,25:37]
        pressure=(qdiff.abs()-p['motor_at']/80.).clamp_min(0.)
        amount=qdiff.sign()*torch.minimum(p['motor_lim'],pressure)
        pair=(f+(1.-f)*p['leg_back'])*(.5*(1.-s)+.5*(1.+s)*p['leg_left'])
        gains=torch.stack((pair*p['hipx'],pair*p['hipy'],pair*p['knee']),dim=2).flatten(1)
        reserve=-amount*gate_l*gains
        lean=(p['angle_gain']*load_angle+p['angular_gain']*pitch_rate).clamp(-.053,.053)
        leg_bias=(f*p['crouch_front']+(1.-f)*p['crouch_rear']+(2.*f-1.)*lean)*gate_l
        bank=(4.*obs[:,:1]).clamp(-.86,.86)*p['sway_damp']*gate_l
        load_bias=torch.stack((bank.expand_as(f+leg_bias),-.5*leg_bias,leg_bias),2).flatten(1)
        release=(soft*leaving*p['return_leg'])*(base[:,:12]-adjusted)*self.units
        step=((reserve+load_bias+release).clamp(-.058,.058)*(LEG_GRID/self.units)).round()
        buffered=torch.cat([adjusted+step/LEG_GRID,wheel_new],1)
        out=torch.where(soft>0.,buffered,out)
        # Taper high hip and knee demand while unloading the front axle.
        # Stay inside the existing leg marker, including its end time.
        if not self.turn:
            early_pad=smooth((age-2.)/12.)*p['catch_early']
            late_pad=smooth((age-p['catch_start'])/p['catch_ramp'])*smooth((122.-age)/p['catch_tail'])
            schedule=torch.where(crest,late_pad,torch.where(support,early_pad,torch.zeros_like(early_pad)))
            protection=smooth((p['catch_limit'].square()-tilt)/(.67*p['catch_limit'].square()))
            authority=schedule*p['catch']*taper*(p['catch_level']+(1.-p['catch_level'])*protection)
            left_side=.5*(1.+s)
            front_scale=f+p['catch_rear']*(1.-f)
            side_x=1.-left_side*(1.-p['catch_left'])
            side_z=left_side+(1.-left_side)*p['catch_right']
            lateral=p['catch_axial']*side_x
            sagittal=p['catch_pitch']*(.5+.5*side_z)
            bend=p['catch_knee']*side_z
            correction=torch.stack((lateral,sagittal,bend),2)*front_scale.unsqueeze(2)
            error=out[:,:12]*self.units-obs[:,9:21]-.5*obs[:,25:37]
            excess=torch.minimum((error.abs()-p['catch_min']/80.).clamp_min(0.),p['catch_span'])
            demand=-error.sign()*excess*correction.flatten(1)
            roll_term=p['catch_bank']*(4.*obs[:,:1]).clamp(-.59,.59)
            trim=(p['catch_bias']+roll_term*s)*f
            pitch_trim=torch.stack((trim*0.,-.5*trim,trim),2).flatten(1)
            change=((demand+pitch_trim)*authority).clamp(-.077,.077)
            hips=out[:,:12]+(change*(LEG_GRID/self.units)).round()/LEG_GRID
            wheel_error=-.405*out[:,12:]-measured
            residual=(wheel_error.abs()-p['catch_gate']).clamp(.0,.31)*wheel_error.sign()
            hub=authority*p['catch_hub']*side_x*f*residual
            wheels=out[:,12:]+hub/.405
            new=torch.cat((hips,wheels),1)
            out=torch.where(authority>0.,new,out)
            # Apply a bounded asymmetric toe-off correction under high
            # compressive knee load. Moderate the accompanying hip motion
            # and keep available drive during the pitching part of the step.
            lift=smooth((age-p['pad_first'])/p['pad_ramp'])
            lift=lift*smooth((p['pad_end']-age)/p['pad_fade'])
            pitched=smooth((load_angle-p['pad_tilt']+.5*p['pad_width'])/p['pad_width'])
            pad=p['pad_gain']*taper*lift*(p['pad_floor']+(1.-p['pad_floor'])*pitched)
            pad=torch.where(crest,pad,torch.zeros_like(pad))
            predicted_error=out[:,:12]*self.units-obs[:,9:21]-.5*obs[:,25:37]
            load=(-predicted_error[:,2::3]-p['pad_limit']/80.).clamp_min(0.)
            contact=smooth(load/.085)
            lp=left_side+(1.-left_side)*p['pad_right']
            hp=f+(1.-f)*p['pad_back']
            relief=p['pad_knee']*torch.minimum(load,p['pad_clear'])
            pitch_damp=p['pad_damp']*(.02*obs[:,27:37:3]*20.).clamp(-.088,.088)
            bend_t=relief+pitch_damp*contact
            side_t=p['pad_shift']+p['pad_roll']*(4.*obs[:,:1]).clamp(-.42,.42)
            front_t=p['pad_bend']+p['pad_level']*contact+p['pad_sag']*s
            flex_t=p['pad_thigh']*bend_t-.5*front_t+p['pad_twist']
            assist=torch.stack((side_t*s,flex_t,bend_t+front_t),2)
            guide=((pad*hp*lp).unsqueeze(2)*assist).flatten(1).clamp(-.082,.082)
            adjusted=out[:,:12]+(guide*(LEG_GRID/self.units)).round()/LEG_GRID
            wheel_diff=-.405*out[:,12:]-measured
            extra=(wheel_diff.abs()-p['pad_threshold']).clamp(.0,.272)*wheel_diff.sign()
            wheel_t=out[:,12:]+pad*f*p['pad_wheel']*extra/.405
            out=torch.where(pad>0.,torch.cat((adjusted,wheel_t),1),out)
            # Reduce persistent flexion by adjusting the stance from the
            # measured knee angle, directly before and during the lift.
            # Preserve the mid-link angle through the paired hip motion.
            progress=smooth((age-p['reach_start'])/p['reach_ramp'])
            progress=progress*smooth((p['reach_end']-age)/p['reach_exit'])
            approach=smooth((age-1.)/22.)*p['reach_lift']
            stage=torch.where(crest,progress,torch.where(support,approach,torch.zeros_like(approach)))
            advance=p['reach_gain']*taper*stage
            direction=2.*f-1.
            angle=.65+direction*obs[:,11:21:3]
            estimate=angle+p['reach_rate']*direction*(20.*obs[:,27:37:3]).clamp(-3.,3.)
            shortage=(estimate-p['reach_angle']).clamp(0.,.48)
            predicted=out[:,:12]*self.units-obs[:,9:21]-.5*obs[:,25:37]
            pressure=(-direction*predicted[:,2::3]-p['reach_threshold']/80.).clamp_min(0.)
            available=1.-p['reach_guard']*smooth(pressure/.076)
            outer=left_side+(1.-left_side)*p['reach_right']
            trim=direction*(f*outer+(1.-f)*p['reach_rear'])
            amount=p['reach_bias']-p['reach_compliance']*shortage*available
            knee=trim*torch.maximum(-p['reach_cap'],torch.minimum(p['reach_cap'],amount))
            arm=(p['reach_turn']*knee+p['reach_axle']*f)*s
            shift=torch.stack((arm,p['reach_ratio']*knee,knee),2).flatten(1)
            update=(advance*shift).clamp(-.092,.092)
            adjusted=out[:,:12]+(update*(LEG_GRID/self.units)).round()/LEG_GRID
            out=torch.where(advance!=0.,torch.cat((adjusted,out[:,12:]),1),out)
            # During the approach, shorten the left diagonal just enough
            # to reduce sustained compression. Coordinate that movement
            # with the right abduction error and relax it during ascent.
            goals=out[:,:12]*self.units
            rate=obs[:,25:37]*.5
            e=goals-obs[:,9:21]-rate
            xerr=e[:,::3]
            bend_error=-direction*e[:,2::3]
            demand=(bend_error-p['carry_min']/80.).clamp_min(0.)
            support_load=torch.minimum(p['carry_span'],demand)
            side_load=torch.minimum(p['carry_span'],(xerr.abs()-p['carry_min']/80.).clamp_min(0.))
            opening=1.-smooth((load_angle+.043*pitch_rate-p['carry_wake'])/.102)
            gate=p['carry_floor']+opening*(1.-p['carry_floor'])
            scale=p['carry_gain']*taper*gate*smooth((age-1.)/14.)
            weight=torch.where(support,scale,torch.zeros_like(scale))
            # Use a paired displacement to transfer part of the support.
            cross=left_side+(1.-left_side)*p['carry_cross']
            axle=f+(1.-f)*p['carry_back']
            pull=(p['carry_length']*support_load[:,:1]+p['carry_bias'])*cross
            lean=(p['carry_roll']*4.*obs[:,:1]).clamp(-.049,.049)
            lift=direction*(pull+lean*s+p['carry_angle'])*axle
            push=p['carry_steer']*(lift*direction)+p['carry_width']*s
            xcorr=side_load*xerr.sign()*(1.-left_side*(1.-p['carry_follow']))
            arm=push*axle-p['carry_axle']*xcorr*f
            leg_shift=torch.stack((arm,p['carry_knee']*lift,lift),2).flatten(1)
            candidate=(weight*leg_shift).clamp(-.098,.098)
            leg_new=out[:,:12]+(candidate*(LEG_GRID/self.units)).round()/LEG_GRID
            sync=weight*p['carry_sync']*(wheel_error.clamp(-.25,.25)*f)
            hub_new=out[:,12:]+sync/.405
            out=torch.where(weight>0.,torch.cat((leg_new,hub_new),1),out)
            # At lift-off the knees become more flexed. Distinguish high
            # flexion and high motor force, tuning the sign of the response
            # separately. Keep the control word in the fractional bits.
            ramp=smooth((age-p['bias_start'])/p['bias_ramp'])
            ramp=ramp*smooth((p['bias_end']-age)/p['bias_fade'])
            gate=p['bias_gain']*ramp*taper
            gate=torch.where(crest,gate,torch.zeros_like(gate))
            upcoming=angle+direction*p['bias_speed']*(20.*obs[:,27:37:3]).clamp(-2.,2.)
            deep=(upcoming-p['bias_max']).clamp(.0,.45)
            compress=torch.minimum(p['bias_clamp'],(bend_error-p['bias_load']/80.).clamp_min(0.))
            stroke=p['bias_react']*compress-p['bias_change']*deep
            stroke=stroke+p['bias_offset']*compress[:,:1]
            stroke=stroke+p['bias_fold']+p['bias_bank']*s*(4.*obs[:,:1]).clamp(-.5,.5)
            link=left_side+(1.-left_side)*p['bias_other']
            back=f+(1.-f)*p['bias_back']
            knee=direction*link*back*stroke
            pitch=p['bias_ratio']*knee+p['bias_front']*f+p['bias_move']*f*s
            shift=(p['bias_arm']+p['bias_widen']*s)*f+torch.zeros_like(knee)
            delta=torch.stack((shift,pitch,knee),2).flatten(1)
            delta=(gate*delta).clamp(-.105,.105)
            proposed=out[:,:12]+(delta*(LEG_GRID/self.units)).round()/LEG_GRID
            roll=p['bias_wheel']*(left_side+(1.-left_side)*p['bias_return'])*f
            hub=out[:,12:]+gate*roll*wheel_error.clamp(-.21,.21)/.405
            out=torch.where(gate>0.,torch.cat((proposed,hub),1),out)

        return torch.where(active,out,action)

    def release_lateral(self,obs,base,output,busy):
        """Unload the front axle as a sidestep rolls out on level ground.

        Only the completed lateral crest carries this signature and age.
        The counter always advances when active. Losing the forward command
        or tilt margin immediately drops the extension. 255 is unreachable.
        """
        p=dict(zip(IMPACT,self.params.split(1,dim=1)))
        old=obs[:,41:53]
        raw=old*LEG_GRID
        u=raw-raw.floor()
        valid=((u[:,:8]==.25)|(u[:,:8]==.75)).all(1,True)&(u[:,8:]==self.exit).all(1,True)
        age=((u[:,:8]==.75).float()*self.bits).sum(1,True)
        v=obs[:,6:7]
        tilt=obs[:,3:5].square().sum(1,True)
        ready=(~busy)&valid&(age>=122.)&(age<p['exit_end'])&(p['exit_gain']>0.)
        ready=ready&(v>.42)&(v<1.35)&(obs[:,7:9].abs().sum(1,True)<.065)
        ready=ready&(obs[:,5:6]<-.91)&(tilt<.145)
        taper=smooth((v-.42)/.18)*smooth((1.35-v)/.24)
        phase=smooth((age-121.)/p['exit_ramp'])*smooth((p['exit_end']-age-1.)/p['exit_fade'])
        upright=smooth((p['exit_tilt'].square()-tilt)/(.72*p['exit_tilt'].square()))
        stable=smooth((p['exit_pitch']+obs[:,3:4]+.052)/.122)
        gate=p['exit_gate']+(1.-p['exit_gate'])*stable
        level=p['exit_gain']*upright*gate*phase*taper
        f=self.f;s=self.s;left=(1.+s)*.5
        side=1.-left*(1.-p['exit_left'])
        fore=left+(1.-left)*p['exit_right']
        pair=f+(1.-f)*p['exit_rear']
        err=base[:,:12]*self.units-obs[:,9:21]-.5*obs[:,25:37]
        arm=err[:,::3];knee=err[:,2::3];thigh=err[:,1::3]
        # Signed PD error in physical angular units. Bound the combined
        # posture and rate correction independently on each joint.
        def reduce(e,threshold):
            return -e.sign()*(e.abs()-threshold/80.).clamp_min(0.)
        hip=reduce(arm,p['exit_threshold'])*p['exit_arm']*side
        bend=reduce(knee,p['exit_start'])*p['exit_knee']*fore
        flex=reduce(thigh,p['exit_start'])*p['exit_thigh']+bend*p['exit_foot']
        leg=torch.stack((hip,flex,bend),2)*pair.unsqueeze(2)
        inertia=p['exit_slew']*((old-base[:,:12])*self.units).clamp(-.054,.054)
        inertia=inertia*torch.stack((side,fore,fore),2).flatten(1)
        change=(leg.flatten(1)+inertia).clamp(-p['exit_range'],p['exit_range'])
        updated=base[:,:12]+level*change/self.units
        # Gradually reduce right front abduction torque as the
        # wheel clears the obstacle. Pre-existing tilt, speed,
        # signature and end-time conditions still have priority.
        blend=smooth((age-121.)/12.)*smooth((p['extend_end']-age)/p['extend_fade'])
        factor=p['extend_gain']*blend*taper
        goals=updated[:,::3]*.125
        arms=obs[:,9:21:3]
        e=goals-arms-.5*obs[:,25:37:3]
        excess=(e.abs()-p['extend_threshold']/80.).clamp_min(0.)
        release=-p['extend_brake']*e.sign()*excess
        posture=-s*p['extend_angle']-(arms+s*.05)
        rate=((old[:,::3]*.125)-goals).clamp(-.092,.092)
        shift=release+posture*p['extend_ratio']+rate*p['extend_slew']
        relief=torch.maximum(-p['extend_width'],torch.minimum(shift,p['extend_width']))
        zero=torch.zeros_like(relief)
        arm=relief*factor*f*(1.-left*(1.-p['extend_left']))
        updated=updated+torch.stack((arm,zero,zero),2).flatten(1)/self.units
        n=((age+1.)/self.bits).floor()
        digits=.25+.5*(n-2.*(n*.5).floor())
        sig=torch.cat((digits,self.exit.expand_as(old[:,8:12])),1)
        updated=((updated*LEG_GRID-sig).round()+sig)/LEG_GRID
        # Keep drive on the rear wheels and trim the excess at the front.
        spin=-.405*base[:,12:]+1.62*obs[:,37:41]
        slack=(spin.abs()-p['exit_slip']).clamp_min(0.)
        cut=spin.sign()*torch.minimum(p['exit_rate'],p['exit_coast']*slack)
        wheels=base[:,12:]+(level*f*(1.-left*(1.-p['exit_side']))/.405)*cut
        # The marker, tilt envelope and forward-only request are checked
        # above. Rejoin the commanded speed gradually as pitch recovers.
        # Compress corrections when wheel feedback stops following or
        # when the base policy requests slow-down. Never reverse a wheel.
        setpoint=-.405*wheels
        rolling=-1.62*obs[:,37:41]
        speed=setpoint+p['return_mix']*(rolling-setpoint)
        shortage=(v-speed).clamp(-.214,.174)
        rolling_ok=1.-smooth(((rolling-setpoint).abs()-p['return_slip'])/.193)
        rolling_ok=1.-p['return_hold']*(1.-rolling_ok)
        underway=smooth((setpoint-p['return_min'])/.283)
        climbing=smooth((-obs[:,3:4]-.012)/p['return_slope'])
        straighten=1.-p['return_yaw']*smooth((4.*obs[:,2:3].abs()-.21)/.61)
        trim=p['return_level']+climbing*p['return_grade']
        trim=trim+p['return_short']*shortage
        trim=trim*(p['return_front']*f+p['return_rear']*(1.-f))
        cap=torch.minimum(p['return_limit'],(v+p['return_range']-setpoint).clamp_min(0.))
        trim=torch.maximum(-p['return_limit'],torch.minimum(trim,cap))
        envelope=p['return_gain']*phase*taper*upright*straighten
        envelope=envelope*(1.-p['return_stay']*(1.-gate))*rolling_ok*underway
        wheels=wheels-envelope*trim/.405
        return busy|ready,torch.where(ready,torch.cat((updated,wheels),1),output)


class Recovery(CoreRecovery):
    def __init__(self,values=None):
        source=dict(values or {})
        turn_impact=source.pop('turn_impact',None)
        impact=source.pop('impact',None)
        damping=source.pop('soften',None)
        extension=source.pop('settle',None)
        pressure=source.pop('equalize',None)
        lateral_pressure=source.pop('unload',None)
        relief=source.pop('relief',None)
        balance=source.pop('distribution',None)
        if relief is not None and balance is None:raise ValueError('Missing distribution stage')
        super().__init__(source)
        self.distribution=None if balance is None else Distribution(balance,relief)
        self.equalize=None if pressure is None else Equalize(pressure)
        self.unload=None if lateral_pressure is None else Equalize(lateral_pressure)
        if self.unload is not None:self.unload.lateral=True
        self.settle=None if extension is None else Settle(extension)
        self.turn_impact=Impact(turn_impact,True) if turn_impact is not None else None
        self.impact=None if impact is None else Impact(impact)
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
        if self.unload is not None:q['unload']=self.unload.specification()
        if self.settle is not None:q['settle']=self.settle.specification()
        if self.damping is not None:q['soften']=self.damping.specification()
        if self.turn_impact is not None:q['turn_impact']=self.turn_impact.specification()
        if self.impact is not None:q['impact']=self.impact.specification()
        rebuilt=Recovery(q)
        if not all(torch.equal(v.cpu(),rebuilt.state_dict()[k])for k,v in self.state_dict().items()):
            raise ValueError('Recovery parameters changed during export')
        return q

    def forward(self,obs,base,prior):
        used,result=super().forward(obs,base,prior)
        if self.distribution is not None:result=self.distribution(obs,result,used)
        if self.equalize is not None:result=self.equalize(obs,result,used)
        if self.unload is not None:result=self.unload(obs,result,used)
        if self.damping is not None:result=self.damping(obs,result,used)
        if self.impact is not None:
            result=self.impact(obs,result,base,used)
            used,result=self.impact.release_lateral(obs,base,result,used)
        if self.turn_impact is not None:result=self.turn_impact(obs,result,base,used)
        if self.settle is not None:
            choose,new=self.settle(obs,base,~used)
            result=torch.where(choose,new,result)
            used=used|choose
        return used,result
