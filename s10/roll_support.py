"""Forward wheel and leg response during recovery from a narrow stance.

Only the preceding handover can engage this mode. Leave it permanently
for the current roll once stance, attitude, speed or command leave the
specified band. The calibrated load increase is limited in target space,
not as a bound on the torques of the real machine.
"""
from torch import nn
import torch
from .control import LEG_GRID,smooth

# Lower and upper search limits, neutral initial point, exploration scale.
CONFIG={
    'front':(0.,.52,.22,.12),
    'rear':(0.,.52,.19,.12),
    'gain_f':(0.,1.65,.62,.31),
    'gain_r':(0.,1.65,.46,.31),
    'fold':(-.056,.092,.012,.024),
    'bend':(-.058,.052,.0,.013),
    'mid_f':(-.039,.041,.0,.011),
    'mid_r':(-.043,.04,.0,.011),
    'sense':(0.,1.,.55,.28),
    'individual':(0.,1.,.21,.26),
    'lag':(.024,.31,.116,.041),
    'span':(.044,.52,.227,.078),
    'level':(.0,.31,.13,.065),
    'tilt':(.058,.21,.15,.027),
    'exit':(.038,.103,.067,.014),
}
NAMES=tuple(CONFIG)

def table():
    return torch.tensor(list(CONFIG.values()),dtype=torch.float32).T.contiguous()

def settings(values=None):
    rows=table()
    out=rows[2].clone()
    for name,u in (values or {}).items():out[NAMES.index(name)]=float(u)
    if not ((out>=rows[0])&(out<=rows[1])).all():raise ValueError('Unknown recovery response')
    return out

class Support(nn.Module):
    def __init__(self,values=None):
        super().__init__()
        self.register_buffer('params',settings(values)[None])
        self.register_buffer('front',torch.tensor([[1.,1.,0.,0.]]))

    def forward(self,obs,base,known,actual):
        p=dict(zip(NAMES,self.params.split(1,dim=1)))
        old=obs[:,41:]
        marker=old[:,:12]*LEG_GRID
        # Half-integers distinguish rolling out of a step from both
        # an active step (integer grid) and unmodified factory walking.
        tagged=((marker-marker.floor())==.5).all(1,True)
        cmd=obs[:,6:9]
        vx=cmd[:,:1]
        velocity=-1.62*obs[:,37:41]
        front=velocity[:,:2].mean(1,True)
        rear=velocity[:,2:].mean(1,True)
        tilt=obs[:,3:5].square().sum(1,True)
        enabled=(tagged|(known&(actual>.079)))&(actual>p['exit'])
        enabled=enabled&(vx>.42)&(vx<1.35)&(cmd[:,1:].abs().sum(1,True)<.09)
        enabled=enabled&(obs[:,5:6]<-.95)&(tilt<p['tilt'].square())
        enabled=enabled&(torch.maximum(front,rear)>.12)
        # Match actual forward wheel speeds to the request only when
        # they drop substantially. Avoid adding effort at a rolling trim.
        lag=vx-(p['sense']*front+(1.-p['sense'])*rear)
        level=smooth((lag-p['lag'])/p['span'])
        fade=smooth((p['tilt'].square()-tilt)/(.55*p['tilt'].square()))
        ramp=smooth((vx-.42)/.18)*smooth((1.35-vx)/.24)
        strength=level*fade*ramp
        legs,wheels=self.adjust(p,base,vx,velocity,lag,strength)
        legs=(torch.floor(legs*LEG_GRID)+.5)/LEG_GRID
        return enabled,torch.cat((legs,wheels),dim=1)

    def adjust(self,p,base,vx,velocity,lag,strength):
        gate=strength*(1.+p['individual']*((vx-velocity-lag)*2.5).clamp(-1.,1.))
        f=self.front
        wheel_target=-.405*base[:,12:]
        gain=f*p['gain_f']+(1.-f)*p['gain_r']
        limit=f*p['front']+(1.-f)*p['rear']
        available=(vx+p['level']-wheel_target).clamp_min(0.)
        correction=gate*gain*available
        wheels=base[:,12:]-torch.minimum(torch.minimum(correction,limit),available)/.405
        # Coordinate the two front and the two hind legs separately.
        # Keep the thigh/shank midpoint unless a dedicated bias is used.
        change=gate*(f*p['fold']-(1.-f)*p['bend'])
        mid=gate*(f*p['mid_f']+(1.-f)*p['mid_r'])
        delta=torch.stack([change*0.,mid-.5*change,change],dim=2).flatten(1)
        legs=base[:,:12]+delta/.25
        return legs,wheels


RESPONSE={
    # Front and rear abduction trim [rad] early in the change of speed.
    'front_bias':(-.035,.035),
    'rear_bias':(-.035,.035),
    'turn_rate':(-.04,.35),
    # During wheel slowdown, reduce the corrections when body angular
    # rates are high. Limit pitch/roll compensation and spot feedback.
    'relief':(0.,1.),
    'pitch':(-.025,.045),
    'roll':(-.025,.045),
    'velocity':(-.012,.016),
    'tracking':(-.15,.48),
    'smoothing':(0.,.59),
    'wheel_smoothing':(0.,.55),
    # Reduce fore/aft wheel stagger measured along the body. Limit the
    # hip target change in radians even at a large joint excursion.
    'align_front':(-.12,.52),
    'align_rear':(-.12,.38),
    'align_cap':(0.,.03),
    'align_relief':(0.,1.),
    'attitude_band':(.022,.29),
    'raise_only':(0.,1.),
    'inclination':(-.16,.52),
    # Seconds of extra pitch/tracking feedback after a front wheel
    # slows. Zero keeps the original, unshortened transient.
    'after_lag':(0.,1.1),
}
RESPONSE.update({'pad_f': (0.0, 1.0), 'pad_r': (0.0, 1.0), 'pad_abd': (0.0, 1.0), 'pad_knee': (0.0, 1.0), 'pad_thigh': (0.0, 1.0), 'pad_arm': (0.0, 28.0), 'pad_floor': (0.0, 25.0), 'pad_damp': (0.0, 1.0), 'pad_window': (0.0, 1.0), 'pad_travel': (0.0, 0.047), 'pad_slew': (0.0, 0.38), 'pad_twist': (-0.03, 0.03), 'pad_offset': (-0.012, 0.012), 'pad_ramp': (0.0, 1.0), 'pad_brake': (0.0, 0.45)})
LAG_INDEX=tuple(RESPONSE).index('after_lag')

class Response(nn.Module):
    """Extra transient terms for straight-line rolling recovery only."""
    def __init__(self,values):
        super().__init__()
        if set(values)-set(RESPONSE):raise ValueError('Unknown rolling feedback term')
        row=[float(values.get(k,.28 if k=='attitude_band' else 0.)) for k in RESPONSE]
        if not all(lo-1.e-8<=v<=hi+1.e-8 for v,(lo,hi) in zip(row,RESPONSE.values())):
            raise ValueError('Invalid rolling feedback limits')
        self.shorten_on_lag=row[LAG_INDEX]>0.
        self.use_pad=values.get('pad_travel',0.)>0.
        self.register_buffer('axes',torch.tensor([[1.,0.,0.]*4]))
        self.register_buffer('params',torch.tensor([row]))
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('front',torch.tensor([[1.,1.,0.,0.]]))
        self.register_buffer('scale',torch.tensor([[.125,.25,.25]*4]))

    def shortened(self,age,vx,velocity):
        # Do not interpret the acceleration ramp as a disturbance.
        # Advance the existing clock only. Never restart or prolong it.
        limit=self.params[:,LAG_INDEX:LAG_INDEX+1]
        slow=vx-torch.minimum(velocity[:,:1],velocity[:,1:2])>.235
        advance=(limit>0.)&(age>=26.)&(age<100.)&slow
        return torch.where(advance,torch.full_like(age,100.),age)

    def forward(self,obs,age,level,band,fade,ramp,base,legs,wheels):
        p=dict(zip(RESPONSE,self.params.split(1,dim=1)))
        # The initial stance adjustment ends after 0.7 seconds. Allow
        # steering feedback only while this trim is active.
        initial=smooth(age/6.)*smooth((35.-age)/16.)*band*fade
        wx,wy,wz=(obs[:,:3]*4.).split(1,1)
        correction=(p['turn_rate']*wz).clamp(-.078,.078)
        turn=-initial*self.side*correction/.405
        trim=self.front*p['front_bias']+(1.-self.front)*p['rear_bias']
        hip=self.side*initial*trim
        # Reduce the extra drive in a fast pitch or roll. The additional
        # response also fades with the duration and tilt limits of RollExit.
        rotation=smooth((wx.abs()+wy.abs()-.18)/.95)
        contact=band*fade*ramp*torch.maximum(level,rotation)
        relief=p['relief']*rotation
        legs=legs+relief*(base[:,:12]-legs)
        wheels=wheels+relief*(base[:,12:]-wheels)
        # Reduce pitch feedback on an already steep climb. The base
        # policy must still be able to lift the body over a high edge.
        normal=smooth((p['attitude_band']-obs[:,3:4].abs())/.041)
        if self.shorten_on_lag:
            until=100.+50.*p['after_lag']
            normal=normal*smooth((until-age)/6.)
        rate=wy-p['raise_only']*wy.clamp_min(0.)
        level_change=p['inclination']*obs[:,3:4]
        fold=((2.*self.front-1.)*self.side*p['roll']*wx-p['pitch']*rate-level_change).clamp(-.035,.035)
        delta=torch.stack((fold*0.,-.5*fold,fold),dim=2).flatten(1)
        prev=obs[:,41:]
        err=obs[:,9:21]-legs*self.scale
        delta=delta+p['velocity']*20.*obs[:,25:37]+p['tracking']*err
        delta=delta+p['smoothing']*(prev[:,:12]-legs)*self.scale
        adjust=contact*normal*delta.clamp(-.027,.027)
        # Hip and knee axes both point along -Y in the SDK model.
        # At equal thigh and shank lengths the sum below gives the
        # centerline angle. The rest angles cancel within each axle.
        mid=obs[:,10:21:3]+.5*obs[:,11:21:3]
        front=p['align_front']*(mid[:,1:2]-mid[:,:1])
        rear=p['align_rear']*(mid[:,3:4]-mid[:,2:3])
        target=self.front*front+(1.-self.front)*rear
        offset=torch.minimum(torch.maximum(target,-p['align_cap']),p['align_cap'])
        offset=offset*self.side*(band*fade*ramp)*(1.-rotation*p['align_relief'])
        adjust=adjust+torch.stack((hip,offset,hip*0.),dim=2).flatten(1)
        # Bound the combined change, including any short overlap.
        legs=legs+adjust.clamp(-.035,.035)/self.scale
        slew=p['wheel_smoothing']*(prev[:,12:]-wheels)
        wheels=wheels+turn+contact*normal*slew.clamp(-.38,.38)
        # Estimated motor load from normalized, measured joint positions
        # and rates. Release some spring displacement above a threshold.
        # Keep an independent geometric bound in radians per joint.
        if self.use_pad:
            rot=smooth((wx.abs()+wy.abs()-.13)/.64)
            loading=torch.maximum(rot,level)
            loaded=p['pad_window']+(1.-p['pad_window'])*loading
            entry=smooth(age/8.)*smooth((31.-age)/12.)
            mask=band*fade*(ramp+p['pad_ramp']*entry).clamp(0.,1.)
            front=self.front
            leg=(front*p['pad_f']+(1.-front)*p['pad_r'])
            strength=torch.stack((p['pad_abd']*leg,p['pad_thigh']*leg,p['pad_knee']*leg),2).flatten(1)
            tau=80.*(legs*self.scale-obs[:,9:21])-40.*p['pad_damp']*obs[:,25:37]
            cap=self.axes*p['pad_arm']+(1.-self.axes)*p['pad_floor']
            move=tau.sign()*(tau.abs()-cap).clamp_min(0.)*strength/80.
            slow=(legs-obs[:,41:53])*self.scale*p['pad_slew']
            bias=p['pad_offset']*entry-p['pad_twist']*wz.clamp(-.6,.6)
            hip=bias*self.side
            shift=torch.stack((hip,hip*0.,hip*0.),2).flatten(1)
            limit=p['pad_travel']
            update=torch.maximum(-limit,torch.minimum(limit,shift-loaded*(move+slow)))
            legs=legs+mask*update/self.scale
            wheel_delta=(obs[:,53:]-wheels)*p['pad_brake']
            wheels=wheels+mask*loaded*wheel_delta.clamp(-.28,.28)
        return legs,wheels


class RollExit(Support):
    """Short, bounded support after accelerating from a slow straight roll.

    Preserve the 57-channel interface. The previous *raw* action carries
    a frame counter in the rounding of the 12 leg setpoints. Quarter and
    three-quarter offsets are disjoint from the stepping and support grids.
    Keep a fixed four-leg signature and use eight digits for the elapsed
    frame number. On an interrupted sequence the tag disappears.
    """
    length=157

    def __init__(self,values,response=None):
        super().__init__(values)
        self.response=Response(response) if response is not None else None
        self.register_buffer('weights',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.]]))
        self.register_buffer('signature',torch.tensor([[.25,.75,.25,.75]]))

    def read(self,old):
        v=old[:,:12]*LEG_GRID
        frac=v-v.floor()
        pattern=(frac[:,8:]==self.signature).all(1,True)
        digits=frac[:,:8]
        valid=pattern&((digits==.25)|(digits==.75)).all(1,True)
        age=((digits==.75).float()*self.weights).sum(1,True)
        return valid&(age>0.)&(age<self.length),age

    def mark(self,legs,age):
        n=(age/self.weights).floor()
        digit=.25+.5*(n-2.*(n*.5).floor())
        frac=torch.cat((digit,self.signature.expand_as(legs[:,8:12])),1)
        return ((legs*LEG_GRID-frac).round()+frac)/LEG_GRID

    def forward(self,obs,base,known,actual):
        p=dict(zip(NAMES,self.params.split(1,dim=1)))
        old=obs[:,41:]
        carry,age=self.read(old)
        previous=-.405*old[:,12:]
        desired=previous.mean(1,True)
        pure=(previous-desired).abs().amax(1,True)<.027
        enter=known&pure&(actual>.025)&(actual<.076)&(desired>.022)&(desired<.132)
        age=torch.where(enter,torch.zeros_like(age),age)
        cmd=obs[:,6:9]
        vx=cmd[:,:1]
        tilt=obs[:,3:5].square().sum(1,True)
        velocity=-1.62*obs[:,37:41]
        front=velocity[:,:2].mean(1,True)
        rear=velocity[:,2:].mean(1,True)
        lag=vx-(p['sense']*front+(1.-p['sense'])*rear)
        enabled=(enter|carry)&(vx>.42)&(vx<1.35)&(cmd[:,1:].abs().sum(1,True)<.02)
        enabled=enabled&(obs[:,5:6]<-.95)&(tilt<p['tilt'].square())
        enabled=enabled&((age<17.)|(torch.maximum(front,rear)>.12))
        enabled=enabled&((age<17.)|(actual>p['exit']))
        if self.response is not None and self.response.shorten_on_lag:
            age=self.response.shortened(age,vx,velocity)
        # Keep the initial acceleration with the stock policy. Fade both
        # the correction and its authority as the transient ends.
        ramp=smooth((age-13.)/13.)*smooth((self.length-age-1.)/20.)
        fade=smooth((p['tilt'].square()-tilt)/(.55*p['tilt'].square()))
        band=smooth((vx-.42)/.18)*smooth((1.35-vx)/.24)
        level=smooth((lag-p['lag'])/p['span'])
        strength=fade*band*ramp*level
        legs,wheels=self.adjust(p,base,vx,velocity,lag,strength)
        if self.response is not None:
            legs,wheels=self.response(obs,age,level,band,fade,ramp,base,legs,wheels)
        return enabled,torch.cat((self.mark(legs,age+1.),wheels),dim=1)


class Crest(RollExit):
    """Extend wheel support briefly when the compact stance opens.

    A distinct signature prevents a straight-roll entry from engaging the
    extension. The counter advances during disengagement as well as during
    intervention, so low velocity or high pitch cannot restart the clock.
    """
    length=122

    def __init__(self,values):
        super().__init__(values)
        self.signature.copy_(torch.tensor([[.75,.25,.75,.25]]))

    def forward(self,obs,base):
        p=dict(zip(NAMES,self.params.split(1,dim=1)))
        old=obs[:,41:]
        raw=old[:,:12]*LEG_GRID
        enter=((raw-raw.floor())==.5).all(1,True)
        valid,age=self.read(old)
        age=torch.where(enter,torch.zeros_like(age),age)
        v=obs[:,6:7]
        speed=-1.62*obs[:,37:41]
        front=speed[:,:2].mean(1,True)
        rear=speed[:,2:].mean(1,True)
        lag=v-p['sense']*front-(1.-p['sense'])*rear
        tilt=obs[:,3:5].square().sum(1,True)
        same=(v>.42)&(v<1.35)&(obs[:,7:9].abs().sum(1,True)<.065)
        active=(enter|valid)&same&(obs[:,5:6]<-.91)&(tilt<.145)
        # Late-stage support only. Measured speed loss, command and body
        # inclination control authority. No terrain observations are used.
        limits=p['tilt']
        fade=smooth((limits.square()-tilt)/(.64*limits.square()))
        window=smooth((age+1.)/7.)*smooth((self.length-age-1.)/16.)
        band=smooth((v-.42)/.18)*smooth((1.35-v)/.24)
        rolling=smooth((torch.maximum(front,rear)-.024)/.118)
        level=smooth((lag-p['lag'])/p['span'])
        strength=level*fade*window*band*rolling
        legs,wheels=self.adjust(p,base,v,speed,lag,strength)
        return active,torch.cat([self.mark(legs,age+1.),wheels],1)


TRACTION={
    'trim':(0.,.85), 'excess':(.0,.48), 'brake':(.04,.46),
    'slower':(0.,.85), 'push':(.0,.32), 'steer':(-.05,.34),
    'lateral':(-.55,.55), 'contact':(0.,1.), 'release':(.0,.105),
    'detect':(.015,.16), 'tilt_stop':(.185,.36), 'front_bias':(-.65,.65),
}

class Traction(Crest):
    """Adjust wheel velocity when recovering forward on a slope.

    Limit overspeed, add a bounded effort if another wheel is slow, and
    counter unintended rotation. All speeds are inferred from encoders,
    previous setpoints and the new command.
    """
    def __init__(self,values,knobs):
        super().__init__(values)
        self.trim=nn.Module()
        if set(knobs)!=set(TRACTION):raise ValueError('Incomplete traction control')
        if not all(lo<=knobs[n]<=hi for n,(lo,hi) in TRACTION.items()):raise ValueError('Invalid traction setting')
        self.trim.register_buffer('params',torch.tensor([[knobs[k]for k in TRACTION]],dtype=torch.float32))
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))

    def forward(self,obs,base):
        use,action=super().forward(obs,base)
        p=dict(zip(TRACTION,self.trim.params.split(1,dim=1)))
        speed=-1.62*obs[:,37:41]
        target=-.405*action[:,12:]
        previous=-.405*obs[:,53:57]
        cmd=obs[:,6:7]
        # On ascent, the projected forward gravity component is negative.
        rise=-obs[:,3:4]
        tilt=obs[:,3:5].square().sum(1,True)
        threshold=p['tilt_stop'].square()
        visible=smooth((rise-p['release'])/p['detect'])
        quiet=smooth((threshold-tilt)/(.55*threshold))
        _,age=self.read(obs[:,41:])
        time=smooth((age+1.)/8.)*smooth((self.length-age-1.)/19.)
        gate=visible*quiet*time*smooth((cmd-.42)/.2)*smooth((1.35-cmd)/.26)
        fast=(speed-cmd-p['excess']).clamp(0.,1.05)
        slow=(cmd-speed-.028).clamp(0.,.66)
        loaded=smooth((previous-speed-.045)/.28)
        f=2.*self.front-1.
        adjust=1.+p['front_bias']*f
        retard=p['trim']*fast*(1.-p['contact']*loaded)
        lower=torch.minimum(p['brake'],torch.minimum(retard,(target-.83*cmd).clamp_min(0.)))
        higher=p['slower']*slow*(1.-.5*p['contact']*(1.-loaded))
        upper=torch.minimum(p['push'],torch.minimum(higher,(1.58*cmd-target).clamp_min(0.)))
        assist=adjust*(upper-lower)
        steer=(p['steer']*4.*obs[:,2:3]+p['lateral']*obs[:,4:5]).clamp(-.126,.126)
        effort=(assist+self.side*steer).clamp(-.34,.245)
        velocity=action[:,12:]-gate*effort/.405
        return use,torch.cat([action[:,:12],velocity],1)


# Auxiliary post-transfer feedback. Use the encoder state and current
# desired joint positions only. All modifications fade out with age.
COMFORT={'ramp':(0.,.34),'hip':(0.,1.35),'motor':(0.,.72),'threshold':(12.,35.),
         'limit':(.005,.072),'damping':(-.051,.051),'release':(.0,.068),
         'duration':(.28,1.),'wheel':(0.,.24),'reserve':(.0,.104),'low':(.0,1.)}

class Comfort(Traction):
    """Bound the change in leg targets during a detected ascent."""
    def __init__(self,values,knobs,extra):
        super().__init__(values,knobs)
        if set(extra)!=set(COMFORT):raise ValueError('Posture fields')
        if not all(lo<=extra[n]<=hi for n,(lo,hi)in COMFORT.items()):raise ValueError('Posture bounds')
        self.posture=nn.Module()
        self.posture.register_buffer('params',torch.tensor([[extra[k]for k in COMFORT]],dtype=torch.float32))
        self.register_buffer('units',torch.tensor([[.125,.25,.25]*4]))
        self.register_buffer('hip',torch.tensor([[1.,0.,0.]*4]))

    def forward(self,obs,base):
        valid,act=super().forward(obs,base)
        p=dict(zip(COMFORT,self.posture.params.split(1,dim=1)))
        _,age=self.read(act)
        old=obs[:,41:57]
        tilt=obs[:,3:5].square().sum(1,True)
        weight=smooth((age-1.)/9.)*smooth((self.length*p['duration']-age)/20.)
        weight=weight*smooth((.107-tilt)/.047)
        rise=smooth((-obs[:,3:4]-p['release'])/.065)
        weight=weight*(p['low']+(1.-p['low'])*rise)
        q=act[:,:12]*self.units
        velocity=20.*obs[:,25:37]
        delta=q-old[:,:12]*self.units
        effort=80.*(q-obs[:,9:21])-2.*velocity
        peak=effort.sign()*(effort.abs()-p['threshold']).clamp_min(0.)/80.
        hold=delta*(1.+(p['hip']-1.)*self.hip)
        adjustment=-p['ramp']*hold-p['motor']*peak
        # Bend the opposing axle pairs according to the body pitch rate.
        pitch=(4.*obs[:,1:2]).clamp(-1.4,1.4)*p['damping']
        pitch=pitch*(2.*self.front-1.)
        bias=torch.stack([0.*pitch,-.5*pitch,pitch],2).flatten(1)
        diff=adjustment+bias
        amount=torch.maximum(-p['limit'],torch.minimum(p['limit'],diff))
        legs=self.mark(act[:,:12]+weight*amount/self.units,age)
        cmd=obs[:,6:7]
        lag=cmd+1.62*obs[:,37:41]
        extra=(lag-.08).clamp(0.,.32)*p['reserve']/.32
        wheels=act[:,12:]+weight*(p['wheel']*(old[:,12:]-act[:,12:]).clamp(-.92,.92)-extra/.405)
        return valid,torch.cat([legs,wheels],1)


# A transient drive correction. It is only evaluated on the narrow
# stance branch of Recovery. A pure forward roll has a separate tag.
GRIP={'flat':(0.,.94),'reserve':(0.,.22),'front':(-.6,.96),
      'slip':(0.,.32),'incline':(0.,.25),'fade':(.18,.41),
      'entry':(0.,1.),'tail':(0.,1.),'gain':(0.,1.35),
      'cap':(.04,.29),'steer':(-.19,.28),'brake':(0.,.53),
      'smooth':(0.,.5),'maxrate':(.13,.53),'effort':(.08,.57)}

class Grip(nn.Module):
    def __init__(self,config):
        super().__init__()
        if set(config)!=set(GRIP) or not all(lo<=config[k]<=hi for k,(lo,hi)in GRIP.items()):
            raise ValueError('Unexpected recovery assistance')
        self.register_buffer('params',torch.tensor([[config[k] for k in GRIP]],dtype=torch.float32))
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('axle',torch.tensor([[1.,1.,-1.,-1.]]))

    def forward(self,obs,goals,phase):
        p=dict(zip(GRIP,self.params.split(1,dim=1)))
        v=obs[:,6:7]
        speed=-1.62*obs[:,37:41]
        previous=-.405*obs[:,53:57]
        requested=-.405*goals[:,12:]
        f=speed[:,:2].mean(1,True)
        r=speed[:,2:].mean(1,True)
        # During the first step, one axle can briefly stop with the other
        # rolling freely. Detect it using only the disparity and lag.
        lag=(v-torch.minimum(f,r)).clamp(0.,.68)
        mismatch=(f-r).abs()
        rising=smooth((-obs[:,3:4]-.017)/.097)
        catching=smooth((lag-.065)/.32)*smooth((mismatch-.043)/.215)
        touch=1.-(1.-rising)*(1.-catching)
        slip=torch.maximum(p['slip']*catching,p['incline']*rising)
        tilt=obs[:,3:5].square().sum(1,True)
        fade=smooth((p['fade'].square()-tilt)/(.62*p['fade'].square()))
        band=smooth((v-.45)/.18)*smooth((1.28-v)/.24)
        # phase one is the support state. In the extension fade every
        # term, including the level-ground drift correction, to zero.
        entry=p['entry'] if phase is None else p['tail']*phase
        gain=entry*fade*band
        # Restore tracking while approaching. In ascent, load the
        # slower axle and limit acceleration on the free wheel.
        bias=(1.+self.axle*p['front'])*slip
        error=(v-speed-.039).clamp(0.,.44)
        headroom=(v+p['reserve']+slip-requested).clamp_min(0.)
        tracking=p['flat']*(v-requested).clamp_min(0.)
        needed=bias+touch*error*p['gain']+tracking
        drive=torch.minimum(p['cap'],torch.minimum(headroom,needed))
        slow=(speed-v-.21).clamp(0.,.61)
        unload=p['brake']*slow*touch
        steer=(p['steer']*obs[:,2:3]*4.).clamp(-.117,.117)
        effort=smooth((p['effort']-(previous-speed))/.13)
        change=drive*effort-unload+touch*steer*self.side
        change=change+p['smooth']*touch*(previous-requested).clamp(-.35,.35)
        rate=p['maxrate']
        lower=torch.maximum(-p['cap'],(previous-requested-rate).clamp_max(0.))
        upper=torch.minimum(p['cap'],(previous-requested+rate).clamp_min(0.))
        add=torch.maximum(lower,torch.minimum(upper,change))
        return torch.cat((goals[:,:12],goals[:,12:]-gain*add/.405),1)


PAD={'spread':(0.,.48),'width':(-.097,.062),'release':(.05,.23),
     'support':(0.,1.),'late':(0.,1.),'damp':(0.,.55),'hips':(.1,2.),
     'torque':(0.,.86),'cap':(10.,30.),'limit':(.005,.088),
     'pitch':(-.058,.078),'roll':(-.059,.059),'bend':(-.034,.053),
     'brake':(0.,.72),'wheel':(0.,.56),'reserve':(0.,.33),
     'hold':(0.,.72),'angle':(.025,.21),'load':(.08,.4)}

class Pad(nn.Module):
    """Smooth body motion after a compact lateral or turning start.

    Stop wheel support after at most 112 samples, including the last
    half-grid sample which triggers the 122-tick exit. The two quarter
    grids for the exit and the straight-roll recovery remain disjoint.
    """
    length=112
    read=RollExit.read
    mark=RollExit.mark

    def __init__(self,config):
        super().__init__()
        if set(config)!=set(PAD) or not all(lo<=config[k]<=hi for k,(lo,hi)in PAD.items()):
            raise ValueError('Invalid damper setting')
        self.register_buffer('params',torch.tensor([[config[k] for k in PAD]],dtype=torch.float32))
        self.register_buffer('weights',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.]]))
        self.register_buffer('signature',torch.tensor([[.25,.25,.75,.75]]))
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('front',torch.tensor([[1.,1.,-1.,-1.]]))
        self.register_buffer('units',torch.tensor([[.125,.25,.25]*4]))
        self.register_buffer('hip',torch.tensor([[1.,0.,0.]*4]))

    def clock(self,obs):
        old=obs[:,41:53]
        v=old*LEG_GRID
        expired=((v-v.floor())==.5).all(1,True)
        active,age=self.read(old)
        age=torch.where(active,age,torch.zeros_like(age))
        # Supply a half grid to the existing entry conditions. No sensor
        # fields or previous wheel commands are changed.
        state=torch.where(active,(v.floor()+.5)/LEG_GRID,old)
        return torch.cat([obs[:,:41],state,obs[:,53:]],1),age+1.,expired

    def forward(self,obs,goals,age,exit_scale):
        p=dict(zip(PAD,self.params.split(1,dim=1)))
        v=obs[:,6:7]
        pitch=4.*obs[:,1:2]
        roll=4.*obs[:,:1]
        speed=-1.62*obs[:,37:41]
        previous=-.405*obs[:,53:57]
        target=-.405*goals[:,12:]
        slow=smooth((v-speed.amin(1,True)-.09)/p['load'])
        incline=smooth((obs[:,3:4].abs()-.012)/p['angle'])
        rate=smooth(((roll.abs()+pitch.abs())-.10)/.57)
        touch=1.-(1.-slow)*(1.-incline)*(1.-rate)
        gate=smooth((v-.45)/.16)*smooth((1.33-v)/.24)
        gate=gate*smooth((.114-obs[:,3:5].square().sum(1,True))/.055)
        entry=exit_scale is None
        gate=gate*(p['support'] if entry else p['late']*exit_scale)
        # Before contact the stance may still be narrow. Reduce residual
        # adduction and limit the opposite excursion on a hard rebound.
        q=goals[:,:12]*self.units
        diff=q-obs[:,41:53]*self.units
        vel=20.*obs[:,25:37]
        predicted=80.*(q-obs[:,9:21])-2.*vel
        high=predicted.sign()*(predicted.abs()-p['cap']).clamp_min(0.)/80.
        hold=p['hold']+(1.-p['hold'])*touch
        change=-p['damp']*(1.+self.hip*(p['hips']-1.))*diff-p['torque']*high
        F,S=self.front,self.side
        hip=.05+S*q[:,::3]
        narrow=(hip-p['release']).clamp(0.,.115)
        wide=(p['width']-hip).clamp(0.,.19)
        spread=p['spread']*S*(wide-narrow)
        fold=p['roll']*roll.clamp(-1.8,1.8)*S*F-p['pitch']*pitch.clamp(-1.8,1.8)
        fold=fold+p['bend']*F*(previous-speed-.118).clamp(0.,.65)
        bias=torch.stack([spread,-.5*fold,fold],2).flatten(1)
        delta=bias+hold*change
        delta=torch.minimum(p['limit'],torch.maximum(-p['limit'],delta))
        raw=goals[:,:12]+gate*delta/self.units
        legs=self.mark(raw,age)
        if entry:
            final=(torch.floor(raw*LEG_GRID)+.5)/LEG_GRID
            legs=torch.where(age<self.length,legs,final)
        else:
            # Retain the signature and digits of the existing exit.
            frac=goals[:,:12]*LEG_GRID
            frac=frac-frac.floor()
            legs=((raw*LEG_GRID-frac).round()+frac)/LEG_GRID
        excess=torch.minimum((target-v-p['reserve']).clamp_min(0.),
                             (speed-v-.082).clamp(0.,.74))
        smooth_wheel=p['wheel']*(previous-target).clamp(-.31,.31)
        change=gate*touch*(smooth_wheel-p['brake']*excess).clamp(-.24,.15)
        return torch.cat([legs,goals[:,12:]-change/.405],1)
