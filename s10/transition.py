"""A low-speed policy with a controlled stop after the compact stepping stance."""
import torch
from .control import MotionPolicy,KEYS,TRIMS,smooth,LEG_GRID,course_wheels,motion_parameters

class TransitionPolicy(MotionPolicy):
    def __init__(self,params=None,prior='models/prior/inverse7.pt',rest=None,profile='legacy',recovery=None):
        super().__init__(params,prior,adaptive=True)
        if profile not in ('legacy','positive','smooth'):raise ValueError('Unknown transition profile')
        self.profile=profile
        self.recovery=None
        if recovery is not None:
            if profile!='smooth':raise ValueError('Stance recovery requires the smooth profile')
            from .handover import Recovery
            self.recovery=Recovery(recovery)
        holding=self.params[0:1].clone()
        values=dict(hip=.101,bias=.014,height=.436,pitch=-.032,load=.11,
                    sag=.95,adapt=.35,cap=5.75,ratecap=.017,rate=.22,
                    roll_k=0.,roll_d=.008,yaw_d=0.,yaw_w=0.,roll_f=30.,roll_v=4.,
                    pitch_f=30.,pitch_v=4.,contact=0.,camber_gain_f=0.,camber_gain_r=0.)
        values.update({k:0. for k in TRIMS})
        if rest:values.update(rest)
        for k,v in values.items():holding[0,KEYS.index(k)]=v
        self.register_buffer('holding',holding)
        # Calibrated independently from active-command targets.
        settle=holding.clone()
        for key,value in {}.items():
            settle[0,KEYS.index(key)]=value
        self.register_buffer('stationary_hold',settle)
    def forward(self,obs):
        v=obs[:,6:9]
        speed=(v.square().sum(1,keepdim=True)+1.e-12).sqrt()
        lateral=v[:,1:2].abs()
        turning=v[:,2:3].abs()*.82
        walk=smooth((lateral+turning)/.022)
        part=turning/(lateral+turning).clamp(min=.00001)
        if self.params.ndim==3:  # vectorized evaluation of independent checkpoints
            x,y,yaw=self.params.unbind(1)
        else:
            x,y,yaw=self.params[0:1],self.params[1:2],self.params[2:3]
        params=motion_parameters(x,y,yaw,walk,part)
        # A leg command has already been issued, and the front/rear and
        # diagonal wheel components are in the compact rolling range. At
        # factory initialization all 16 previous actions are zero.
        wheels=obs[:,53:57]*5.
        diff0=(wheels*self.low.front).mean(1,True)
        diff1=(wheels*self.low.diag).mean(1,True)
        rolling=(diff0.square()+diff1.square() < (self.low.stride_amplitude*1.025)**2)
        rolling=rolling|course_wheels(wheels)
        # During some ordinary stops the factory wheel pattern also passes
        # the magnitude test. Check the 12 previous leg setpoints as well.
        previous=obs[:,41:53]*LEG_GRID
        compact=(previous-previous.round()).abs().amax(1,True)==0.
        stored=obs[:,41:53]
        # A nonzero active command always uses the original recognition
        # rule. The markers come from exact float32 actions, never sensors.
        stationary=(v.abs().amax(1,True)==0.)
        arc,_=self.low.read_turn(stored,self.low.arc_pattern)
        opening,_=self.low.read_turn(stored,self.low.opening_pattern)
        turn,_=self.low.read_turn(stored)
        trim,_=self.low.read_turn(stored,self.low.trim_pattern)
        decelerating=(diff0.square()+diff1.square()<1.e-10)
        recognized=arc|opening|turn|trim|decelerating
        peak=wheels.abs().amax(1,True)
        # The old marked, compact, small-phase test stays in force. The
        # continuation is only for nearly level, opposing wheel targets.
        straight=wheels.mean(1,True).abs()<1.55
        carry=stationary&recognized&straight&(peak<4.2)&(obs[:,5:6]<-.96)
        rolling=rolling&compact&(stored.abs().amax(1,True)>.04)&((peak<2.8)|carry)
        brake=smooth((.020-speed)/.016)*rolling.float()
        # A rolling stop does not need the inward hip motion used for
        # braking from a step. Gradually reintroduce the stepping hold
        # when measured leg spacing is already narrow.
        if self.profile=='smooth':
            camber=(obs[:,9:21:3]*self.low.side).mean(1,True)
            ix=KEYS.index('coast_pose')
            brake=brake*(1.-self.holding[:,ix:ix+1]*smooth((.061-camber)/.036))
        goal=torch.where(stationary,self.stationary_hold,self.holding)
        params=params+brake*(goal-params)
        base=self.official(obs)
        limited=obs
        if self.profile!='legacy':
            # Limit only the stepping stroke. The original command sets
            # the blend with the factory policy. No limit in rolling mode.
            demand=v[:,1:3].abs().sum(1,True)
            over=(demand-.051).clamp_min(0.)
            bounded=.051+.004*over/(.004+over)
            ratio=(bounded/demand.clamp_min(.0001)).clamp_max(1.)
            limited=torch.cat([obs[:,:7],v[:,1:3]*ratio,obs[:,9:]],1)
        alt=self.low(limited,params)
        tilt=obs[:,3:5].square().sum(1,keepdim=True)
        engage=torch.where(rolling,torch.ones_like(speed),smooth((speed-.002)/.016))
        gate=engage*smooth((.19-speed)/.105)*smooth((.075-tilt)/.05)
        if self.profile in ('positive','smooth'):
            # The two stepping gaits were trained for positive commands.
            # Leave reverse stepping to the original controller and use a
            # smooth transition across small joystick changes around zero.
            reverse=(-v[:,1:3]).amax(1,True).clamp_min(0.)
            gate=gate*(1.-smooth(reverse/.018))
        # Sine-squared tilt alone is also small when inverted.
        gate=torch.where(obs[:,5:6]<-.85,gate,torch.zeros_like(gate))
        mixed=base+gate*(alt-base)
        # Preserve the differential wheel motion through the first half of
        # the speed transition. Otherwise the gait can lose phase coherence.
        err=alt[:,12:]-mixed[:,12:]
        modal=self.low.front*(err*self.low.front).mean(1,True)+self.low.diag*(err*self.low.diag).mean(1,True)
        mixed=torch.cat([mixed[:,:12],mixed[:,12:]+modal*smooth((gate-.12)/.35)*walk],1)
        if self.profile=='smooth':
            # A high-speed request can arrive mid-step. When the legs
            # are still in the narrow stance, the first factory setpoint
            # may jump by >0.2 rad. Limit leg travel while the stance
            # opens. Only the low-speed branch issues quantized targets.
            # Retain this property when nearly all of a step is active.
            mark=(gate>=.8)&(walk>.99)
            low_legs=mixed[:,:12]
            low_legs=torch.where(mark,(low_legs*LEG_GRID).round()/LEG_GRID,low_legs)
            mixed=torch.cat([low_legs,mixed[:,12:]],1)
            old=obs[:,41:]
            change=base-old
            leg=change[:,:12]
            width=(obs[:,9:21:3]*self.low.side).mean(1,True)
            largest=(leg*self.low.scale[:,:12]).abs().amax(1,True)
            fraction=(.010/largest.clamp(min=.00001)).clamp(max=1.)
            leg_step=fraction*leg
            # Do not latch into this mode. Each limited step must move
            # the commanded mean hip angle outwards by at least 2 mrad.
            opening=-(leg_step[:,::3]*self.low.side).mean(1,True)*.125
            release=compact&(old[:,:12].abs().amax(1,True)>.04)&(speed>=.19)&(width>.092)
            release=release&(largest>.010)&(opening>=.002)&(tilt<.025)&(obs[:,5:6]<-.95)
            if self.recovery is not None:
                # Do not alternate between two independent smoothing laws.
                rolling_out=(v[:,:1]>=.19)&(v[:,1:].abs().sum(1,True)<.11)
                release=release&(~rolling_out)
            eased=((old[:,:12]+leg_step)*LEG_GRID).round()/LEG_GRID
            wheels=old[:,12:]+(.36+.64*fraction)*change[:,12:]
            following=torch.where(release,torch.cat([eased,wheels],1),torch.where(gate>=1.,alt,mixed))
            if self.recovery is not None:
                applied,following=self.recovery(obs,base,following)
                release=release|applied
            return torch.where((gate<=0.)&(~release),base,following)
        return torch.where(gate<=0.,base,torch.where(gate>=1.,alt,mixed))
