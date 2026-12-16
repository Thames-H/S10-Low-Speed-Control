"""Low-speed S10 controller. Input and output match S10PolicyRunner.

All controller state is the previous physical action already present in the
SDK observation. The common and left/right wheel speeds set forward speed
and turn rate. The small front/rear and diagonal rolling motions form a
quadrature pair at the stepping frequency. Their direction gives the gait
phase, and their amplitude controls the gradual transfer of support.
"""
from pathlib import Path
import math
import hashlib
import numpy as np
import torch
from torch import nn

from .train_inverse import load as load_prior
from .turn_balance import Balance,CONFIG as BALANCE_CONFIG
from baseline import POLICY, POLICY_SHA256, DEFAULT, SCALE, TO_POLICY
# A fixed grid for compact leg setpoints also distinguishes a previous
# low-speed stance from a factory output on release. The SDK saves the raw
# action before scaling. Maximum angular rounding is 0.25 / (2 * 65536)
# radians. Wheel commands and all factory outputs retain their precision.
LEG_GRID=65536.

# Columns are lower bound, upper bound, forward, side step, turn-in-place.
CONFIG = {
    'hip':     (.022,.235,.047,.165,.155),
    'bias':    (-.01,.09,.002,.061,.060),
    'height':  (.417,.451,.429,.441,.44),
    'pitch':   (-.068,.038,-.027,-.025,-.025),
    'freq':    (.75,2.5,1.5,1.48,1.4),
    'swing':   (.22,.53,.33,.36,.34),
    'lift':    (.0008,.016,.003,.005,.003),
    'width':   (.09,.49,.28,.245,.27),
    'y_gain':  (.0,2.6,1.,1.5,1.35),
    'w_gain':  (.0,2.6,1.,1.,1.),
    'x_gain':  (.88,1.15,1.017,1.,1.),
    'w_wheel': (.2,3.,1.,1.1,1.1),
    'com':     (-.05,.09,.0,.025,.025),
    'sag':     (.75,1.18,1.,.99,.99),
    'd_vel':   (.0,2.,1.,1.,1.),
    'd_acc':   (-.2,1.4,.5,.4,.4),
    'load':    (-.18,.22,.10,.0,.0),
    'lead':    (-.062,.066,.0,.006,.006),
    'move':    (-.2,.05,-.09,-.085,-.085),
    'rate':    (.14,.98,.24,.52,.48),
    'roll_k':  (-.6,.6,0.,0.,0.),
    'roll_d':  (-.06,.08,.0,.012,.012),
    'yaw_d':   (-.025,.16,.0,.040,.04),
    'yaw_w':   (-.7,3.,.0,.55,.55),
    'roll_f':  (-120.,250.,0.,40.,40.),
    'roll_v':  (-18.,30.,0.,6.,6.),
    'pitch_f': (-120.,250.,0.,60.,60.),
    'pitch_v': (-18.,30.,0.,5.,5.),
    'shift':   (-.04,.04,.0,.0,.0),
    'offset':  (-.45,.45,.0,.0,.0),
    'skew':    (-.32,.32,.0,.0,.0),
    'ff_x':    (-.12,.12,.0,.0,.0),
    'rise':    (.13,.65,.3,.38,.38),
    'shape':   (.0,1.,.5,.5,.5),
}
BASIC=tuple(CONFIG)
CONFIG.update({
    'entry':   (.35,2.60,1.,1.35,1.35),
    'cap':     (4.2,13.,5.95,8.45,8.9),
    'adapt':   (.0,.90,0.,.26,.3),
    'ratecap': (.012,.055,.016,.038,.036),
    'abias':   (.015,.095,.045,.047,.047),
    'start_z': (.419,.44,.429,.43,.43),
    'contact': (-.6,.65,0.,0.,0.),
    'extend':  (-.012,.010,.0,.0,.0),
    'shift_f': (-.052,.052,.0,.0,.0),
    'k_bias':  (-.05,.05,0.,0.,0.),
})
GEOMETRY=tuple(CONFIG)
# Small learned motor trims are in N m before converting to a PD target.
# They can unload a particular hot joint without increasing global gains.
TRIMS=tuple('trim_'+leg+'_'+name for leg in ('fl','fr','hl','hr') for name in ('x','y','knee'))
for j,name in enumerate(TRIMS):
    bound=2.6 if j%3==0 else 1.3
    CONFIG[name]=(-bound,bound,0.,0.,0.)
CONFIG.update({
    'speed_feedback':(0.,1.,0.,0.,0.),
    'integral':(.04,.46,.22,.22,.22),
    'forget':(.009,.24,.035,.035,.035),
    'yaw_feedback':(0.,1.,0.,0.,0.),
    'yaw_integral':(.025,.7,.24,.24,.24),
    'yaw_forget':(.01,.35,.06,.06,.06),
})
V3_KEYS=tuple(CONFIG)
CONFIG.update({
    'round_step':(0.,1.,0.,0.,0.),
    'round_load':(0.,1.,0.,0.,0.),
    'round_lift':(0.,1.,0.,0.,0.),
    'drive_cap':(.08,.62,.13,.13,.13),
})
V4_KEYS=tuple(CONFIG)
CONFIG.update({
    # Low-speed feedback gains. Zero loop gain preserves earlier policies.
    'loop':(0.,.18,0.,0.,0.),
    'leak':(.001,.085,.009,.009,.009),
    'limit':(.015,.145,.035,.033,.045),
    'wheel_mix':(0.,9.,0.,0.,.30),
    'estimate':(.86,1.14,1.,1.,1.),
})
V5_KEYS=tuple(CONFIG)
CONFIG.update({
    # Optional compliance at the lightly loaded front right pitch motor
    # and the rolling pair sharing its side. All terms vanish in drive.
    'soft_pitch':(0.,.92,0.,0.,0.),
    'soft_limit':(.25,1.60,.65,.65,.85),
    'follow_wheel':(-.3,.96,0.,0.,0.),
    'follow_rate':(-.6,.60,0.,0.,0.),
    'lowpass_knee':(0.,.72,0.,0.,0.),
})
V6_KEYS=tuple(CONFIG)
CONFIG.update({
    'yaw_pre':(-.3,1.45,0.,0.,0.),
    'yaw_servo':(-.4,1.75,0.,0.,0.),
})
FIT_KEYS=tuple(CONFIG)
CONFIG.update({
    'camber_front':(.035,.079,.055,.055,.055),
    'camber_rear':(.018,.064,.038,.038,.038),
    'camber_gain_f':(0.,2.2,0.,0.,0.),
    'camber_gain_r':(0.,2.2,0.,0.,0.),
})
ROLL_KEYS=tuple(CONFIG)
CONFIG.update({
    # Optional translation control while side-stepping or turning.
    'x_loop':(0.,.175,0.,0.,0.),
    'x_leak':(.003,.17,.030,.030,.030),
    'x_center':(0.,1.,0.,0.,0.),
    'y_damp':(-.24,.65,0.,0.,0.),
    # Positive knee torque lifts the front wheels. Reverse in the rear.
    'lift_effort':(.25,4.,1.8,1.8,1.8),
    'lift_soft':(0.,1.,0.,0.,0.),
    'lift_front':(0.,1.,0.,0.,0.),
    # Optional compliance on release, in common and yaw modes.
    'hold_lateral':(-.22,.76,0.,0.,0.),
    'hold_turn':(-.22,.76,0.,0.,0.),
    'brake_i':(0.,1.4,0.,0.,0.),
    'brake_leak':(.005,.28,.035,.035,.035),
    'brake_twist':(0.,.09,0.,0.,0.),
    'drive_odom':(0.,1.,0.,0.,0.),
    'drive_slew':(.10,.65,.18,.18,.18),
    'drive_p':(0.,.82,0.,0.,0.),
})
TRAIN7_KEYS=tuple(CONFIG)
CONFIG.update({
    # A persistent lateral speed shortfall can mean that a loaded wheel
    # failed to release. Increase the swing clearance or transfer more load
    # before increasing the commanded lateral stroke any further.
    'extra_lift':(-.002,.010,0.,0.,0.),
    'extra_extend':(-.004,.009,0.,0.,0.),
    'extra_sag':(-.15,.26,0.,0.,0.),
    'extra_flex':(-.065,.04,0.,0.,0.),
    'extra_gain':(-.46,.32,0.,0.,0.),
    'extra_soft':(0.,1.,0.,0.,0.),
    'assist_start':(.015,.41,.12,.12,.12),
    'assist_range':(.2,.93,.58,.58,.58),
})
PRE_SHAPE=tuple(CONFIG)
# Low-order periodic residuals can reduce speed ripple when a diagonal
# changes contact. A coefficient is in radians for leg angles, rad/s for
# wheel velocity. The same quadrature pair drives all of these terms.
MODE_LIMIT={'sway':.017,'twist':.017,'knee_roll':.014,'knee_pitch':.014,
            'knee_diag':.018,'balance':.009,'roll_speed':.20,'steer':.21}
MODES=tuple(MODE_LIMIT)
WAVES=('c1','s1','c2','s2','c3','s3')
for group,limit in MODE_LIMIT.items():
    for wave in WAVES:CONFIG[group+'_'+wave]=(-limit,limit,0.,0.,0.)
CONFIG.update({
    'fr_h_speed':(-.22,.22,0.,0.,0.),
    'fr_k_speed':(-.22,.22,0.,0.,0.),
    'fr_h_delta':(-.22,.22,0.,0.,0.),
    'fr_k_delta':(-.22,.22,0.,0.,0.),
    'fr_h_force':(-.060,.060,0.,0.,0.),
    'fr_k_force':(-.025,.025,0.,0.,0.),
    'fr_pitch':(-.55,.55,0.,0.,0.),
    'release_force':(0.,1.6,0.,0.,0.),
    'release_floor':(.10,1.7,.58,.58,.58),
    'release_phase':(-.12,.07,-.052,-.052,-.052),
    'release_width':(.045,.18,.115,.115,.115),
    'release_limit':(.008,.048,.028,.028,.028),
    'release_side':(0.,1.,0.,0.,0.),
    'extra_bias':(-.035,.045,0.,0.,0.),
    'extra_load':(-.36,.24,0.,0.,0.),
    'drive_steer':(-.12,.12,0.,0.,0.),
    'drive_entry':(-.25,.25,0.,0.,0.),
    'initial_phase':(-.5,.5,0.,0.,0.),
    'entry_diag':(-.34,.34,0.,0.,0.),
    'entry_load':(-.28,.28,0.,0.,0.),
    'entry_height':(-.009,.009,0.,0.,0.),
    'turn_start':(.16,.85,.47,.47,.47),
    'turn_range':(.12,.75,.42,.42,.42),
    'turn_lift':(-.001,.006,0.,0.,0.),
    'turn_extend':(-.003,.005,0.,0.,0.),
    'turn_sway':(-.015,.015,0.,0.,0.),
    'turn_roll':(-.013,.013,0.,0.,0.),
    # Restore steering authority when right-wheel tracking would reinforce
    # a large previous differential. Values are in wheel radians per second.
    'steer_guard':(0.,1.,0.,0.,0.),
    'steer_onset':(.18,2.5,1.,1.,1.),
    'drive_decay':(0.,.95,0.,0.,0.),
    # Corrections in Nm during the narrow posture after standing up.
    'narrow_fl':(-2.0,2.0,0.,0.,0.),
    'narrow_fr':(-2.0,2.0,0.,0.,0.),
    'narrow_hl':(-2.0,2.0,0.,0.,0.),
    'narrow_hr':(-2.0,2.0,0.,0.,0.),
    'narrow_pitch':(-1.45,1.45,0.,0.,0.),
    'narrow_roll':(-1.45,1.45,0.,0.,0.),
    'narrow_diag':(-1.45,1.45,0.,0.,0.),
    'narrow_steer':(-.25,.25,0.,0.,0.),
    # Corrections to front versus hind stroke during lateral motion.
    'side_rate':(-.5,2.1,0.,0.,0.),
    'side_bend':(-4.,7.,0.,0.,0.),
    'side_roll':(-2.5,3.8,0.,0.,0.),
    'side_level':(.0,.045,.018,.018,.018),
    'side_limit':(.008,.15,.065,.065,.065),
    'spin_pitch':(-.8,2.1,0.,0.,0.),
    'spin_load':(-.045,.045,0.,0.,0.),
    'spin_lat':(-.010,.010,0.,0.,0.),
    'fr_extend_soft':(0.,1.,0.,0.,0.),
    'fr_extend_max':(2.35,6.5,4.,4.,4.),
    'spin_release':(0.,1.60,0.,0.,0.),
    'spin_clearance':(0.,.047,0.,0.,0.),
    'spin_corners':(0.,1.,0.,0.,0.),
    'spin_bias':(-.055,.065,0.,0.,0.),
    'spin_support':(-.23,.23,0.,0.,0.),
    'spin_cap':(.10,.72,.19,.19,.19),
    'spin_threshold':(.03,.4,.14,.14,.14),
    'spin_tuck':(-.018,.044,0.,0.,0.),
    'quadrature':(.16,1.,1.,1.,1.),
    'fr_memory':(-.44,.44,0.,0.,0.),
    'fr_turn':(-.55,.55,0.,0.,0.),
    'fr_roll':(-.44,.44,0.,0.,0.),
    'fr_abd':(-.15,.15,0.,0.,0.),
    'fr_abd_delta':(-.09,.09,0.,0.,0.),
    'extra_filter':(-.45,.22,0.,0.,0.),
    'extra_extension':(0.,1.,0.,0.,0.),
    'extra_offset':(-.32,.32,0.,0.,0.),
    'entry_steer':(-1.5,7.,0.,0.,0.),
    'entry_speed':(-.08,.48,0.,0.,0.),
    'entry_twist':(-.020,.026,0.,0.,0.),
    'entry_stroke':(-.8,2.7,0.,0.,0.),
    'entry_span':(.16,1.,.53,.53,.53),
    # Lateral stance recovery from measured yaw and leg spread. The
    # corrections default to zero so recorded earlier policies are exact.
    'balance_start':(.035,.29,.147,.147,.147),
    'balance_range':(.025,.24,.085,.085,.085),
    'balance_bend':(0.,16.,0.,0.,0.),
    'balance_width':(0.,22.,0.,0.,0.),
    'balance_load':(-.27,.14,0.,0.,0.),
    'balance_filter':(-.35,.15,0.,0.,0.),
    'balance_lift':(-.002,.004,0.,0.,0.),
    'balance_yaw':(-.13,.055,0.,0.,0.),
    # Soft position error bounds while foot spacing changes on entry.
    'entry_soft':(0.,1.,0.,0.,0.),
    'entry_fade':(.0,.92,.59,.59,.59),
    'entry_fl':(2.6,12.,5.5,5.5,5.5),
    'entry_hr':(1.9,12.,3.8,3.8,3.8),
    'entry_fr':(.4,12.,12.,12.,12.),
    'side_hold':(0.,1.,0.,0.,0.),
    'side_leak':(.0005,.20,.035,.035,.035),
    'side_gain':(.004,1.6,.25,.25,.25),
    'side_stroke':(-.32,4.,0.,0.,0.),
    'side_cap':(.012,.52,.26,.26,.26),
    'fr_loaded_pitch':(-.68,1.25,0.,0.,0.),
    'fr_loaded_roll':(-.48,.46,0.,0.,0.),
    'fr_loaded_change':(-.24,.24,0.,0.,0.),
    'fr_free_speed':(-.55,1.07,0.,0.,0.),
    'fr_start_slip':(-.55,.45,0.,0.,0.),
    'fr_start_thigh':(-.13,.13,0.,0.,0.),
    # Limit the final left/right velocity difference while preserving the
    # integral estimate shared by the common and steering wheel modes.
    'side_project':(0.,1.,0.,0.,0.),
    # Allocate the slow error integral to heading during a lateral walk.
    # Its carrier is independent of traction and steering corrections.
    'side_integral':(0.,1.,0.,0.,0.),
    'side_speed':(0.,1.,0.,0.,0.),
    'side_speed_limit':(.012,.065,.035,.035,.035),
    'side_turn_limit':(.03,.135,.06,.06,.06),
    # The two ends of the body can lose swing clearance differently
    # when sideways loading is asymmetric. Use sustained signed heading
    # effort to limit extra steering and adjust the corresponding lift.
    'side_angle':(.03,.22,.22,.22,.22),
    'side_relax':(0.,1.,0.,0.,0.),
    'side_reduce':(0.,1.,0.,0.,0.),
    'side_lift':(-.003,.006,0.,0.,0.),
    'side_support':(-.14,.14,0.,0.,0.),
    # Sideways motion on a high-friction floor can gradually pull the
    # rolling contacts closer to the centreline. Reduce adduction only
    # after measured stance width or roll exceeds the fitted deadband.
    'abreast':(.106,.205,.161,.161,.161),
    'abduct_gain':(0.,2.8,0.,0.,0.),
    'abduct_roll':(0.,2.,0.,0.,0.),
    'abduct_support':(0.,1.,1.,1.,1.),
    'abduct_load':(-.20,.18,0.,0.,0.),
    'abduct_trim':(-.36,.63,0.,0.,0.),
    'abduct_slow':(0.,1.,0.,0.,0.),
    # Extra right-wheel speed compensation as the leg changes direction
    # on entry. The pitch rates and contact estimate are from the SDK.
    'fr_start_pitch':(-.15,.15,0.,0.,0.),
    'fr_start_knee':(-.15,.15,0.,0.,0.),
    'fr_start_lean':(-.56,.56,0.,0.,0.),
    'fr_start_free':(-.65,1.,0.,0.,0.),
    'fr_free_slip':(-.71,.71,0.,0.,0.),
    'fr_free_load':(-.11,.11,0.,0.,0.),
    # During a lateral step the two sides can produce asymmetric yaw
    # pulses. Preserve their signed area in the heading observation
    # without increasing the allowed steering or wheel commands.
    'side_peak':(.0,.55,0.,0.,0.),
    'side_retain':(.0,.99,0.,0.,0.),
    # Stance adjustments during the first load transfers only. Foot
    # spacing in swing, hip-effort biases, diagonal leg flexion and
    # local step height are distinct so all 16 efforts can be compared.
    'intro_close':(-.022,.061,0.,0.,0.),
    'intro_center':(-.022,.045,0.,0.,0.),
    'intro_fl':(-3.4,2.4,0.,0.,0.),
    'intro_fl_mid':(-3.4,2.4,0.,0.,0.),
    'intro_hr':(-3.4,2.4,0.,0.,0.),
    'intro_hr_mid':(-3.4,2.4,0.,0.,0.),
    'intro_pair':(-.039,.044,0.,0.,0.),
    'intro_pair_mid':(-.039,.044,0.,0.,0.),
    'intro_knee':(-.035,.034,0.,0.,0.),
    'intro_knee_mid':(-.035,.034,0.,0.,0.),
    'intro_lift':(-.0026,.0045,0.,0.,0.),
    'intro_extend':(-.005,.006,0.,0.,0.),
    'intro_sag':(-.22,.20,0.,0.,0.),
    'intro_follow':(-.28,.32,0.,0.,0.),
    'intro_soft':(-.25,.43,0.,0.,0.),
    # At rest the rolling and stepping postures differ. Reuse the
    # established stance on re-entry only after a marked low-speed stop.
    'coast_pose':(0.,1.,0.,0.,0.),
    'rejoin':(0.,1.,0.,0.,0.),
    'rejoin_phase':(-.5,.5,0.,0.,0.),
    'rest_fl':(-1.,1.,0.,0.,0.),
    'rest_fr':(-1.,1.,0.,0.,0.),
    'rest_hl':(-1.,1.,0.,0.,0.),
    'rest_hr':(-1.,1.,0.,0.,0.),
    'acquire_rate':(-1.,2.6,0.,0.,0.),
    'acquire_spin':(-.085,.14,0.,0.,0.),
    'acquire_steer':(-.32,.42,0.,0.,0.),
    'acquire_bias':(-.012,.012,0.,0.,0.),
    'acquire_drive':(-.019,.019,0.,0.,0.),
    'acquire_damp':(-.24,.74,0.,0.,0.),
    'acquire_tilt':(-.18,.18,0.,0.,0.),
    'acquire_roll':(-.64,.64,0.,0.,0.),
    'acquire_lat':(-.019,.019,0.,0.,0.),
    'roll_i':(0.,1.65,0.,0.,0.),
    'roll_forget':(0.,.1,.002,.002,.002),
    'roll_bound':(.008,.37,.1,.1,.1),
    'roll_switch':(.016,.75,.12,.12,.12),
    # Attenuate diagonal loading while the starting stance is wide.
    'plant_share':(0.,.63,0.,0.,0.),
    'plant_pair':(-.4,.4,0.,0.,0.),
    'plant_hl':(-3.4,2.4,0.,0.,0.),
    'plant_fr':(-3.4,2.4,0.,0.,0.),
    'plant_hl_mid':(-3.4,2.4,0.,0.,0.),
    'plant_fr_mid':(-3.4,2.4,0.,0.,0.),
    'plant_swing':(-.023,.037,0.,0.,0.),
    'plant_support':(-.023,.037,0.,0.,0.),
    'plant_upper':(4.7,12.,7.8,7.8,7.8),
    'plant_relax':(0.,1.,0.,0.,0.),
    'plant_relax_hl':(0.,1.,0.,0.,0.),
    'plant_speed':(0.,1.,0.,0.,0.),
    'plant_release':(.24,.91,.59,.59,.59),
    # Integrate lateral ground-speed error during a spin. Gain in s^-1.
    'spin_drift':(0.,6.,0.,0.,0.),
    'spin_decay':(.0,.065,.002,.002,.002),
    'spin_span':(.0004,.003,.0013,.0013,.0013),
    'spin_ref':(.006,.015,.01038,.01038,.01038),
    'spin_trim':(-.002,.002,0.,0.,0.),
    'spin_range':(.004,.019,.012,.012,.012),
    # Temporary changes to the gait during the first support exchanges.
    # End at the nominal learned cycle with zero phase-velocity jump.
    'onset_freq':(-.35,1.25,0.,0.,0.),
    'onset_rate':(-.36,.42,0.,0.,0.),
    'onset_cap':(-.025,.035,0.,0.,0.),
    'onset_center':(-.056,.06,0.,0.,0.),
    'onset_level':(-.041,.045,0.,0.,0.),
    'onset_pitch':(-.04,.04,0.,0.,0.),
    'onset_lag':(-.11,.11,0.,0.,0.),
    'onset_lead':(-.065,.065,0.,0.,0.),
    'onset_shift':(-.082,.082,0.,0.,0.),
    'onset_front':(-.085,.085,0.,0.,0.),
    'onset_width':(-.19,.24,0.,0.,0.),
    'onset_thigh':(-.043,.043,0.,0.,0.),
    'onset_fold':(-.065,.065,0.,0.,0.),
    'onset_lean':(-.18,.18,0.,0.,0.),
    'onset_tilt':(-.22,.22,0.,0.,0.),
    'onset_twist':(-.065,.065,0.,0.,0.),
    'onset_unload':(-.19,.25,0.,0.,0.),
    'drift_stroke':(-.5,1.5,1.,1.,1.),
    'drift_support':(-.18,.22,0.,0.,0.),
    'drift_clearance':(-.0028,.0028,0.,0.,0.),
    'drift_width':(-.022,.022,0.,0.,0.),
    'drift_contact':(-.035,.035,0.,0.,0.),
    'drift_pitch':(-.018,.018,0.,0.,0.),
})
# A bounded posture correction for the first part of a straight roll.
# The two terms decay with measured front stance change. They have no
# dependence on elapsed time and are inactive on a step or release.
ROLL_TRIMS=tuple('glide_'+phase+'_'+k[5:] for phase in ('early','mid') for k in TRIMS)
CONFIG.update({k:(-.52,.52,0.,0.,0.) for k in ROLL_TRIMS})
CONFIG.update(glide_steer_early=(-.21,.21,0.,0.,0.),glide_steer_mid=(-.21,.21,0.,0.,0.))
# Independent hip compliance. The thresholds act on an estimate at the
# start of a control interval. The integrated load still needs to be measured.
for corner in ('fl','hr','hl'):
    CONFIG.update({
        'yield_'+corner:(0.,.98,0.,0.,0.),
        'yield_start_'+corner:(0.,.98,0.,0.,0.),
        'yield_limit_'+corner:(.1,7.6,3.,3.,3.),
        'yield_entry_'+corner:(.1,8.2,4.,4.,4.),
        'yield_bias_'+corner:(-.54,.54,0.,0.,0.),
    })
CONFIG.update(yield_damping=(0.,1.16,.58,.58,.58),
              yield_tilt=(.009,.076,.04,.04,.04),
              yield_shift=(.0,.67,.27,.27,.27),
              yield_range=(.55,5.,2.55,2.55,2.55))
CONFIG.update(drag_assist=(0.,1.,0.,0.,0.),
              drag_floor=(.005,.15,.018,.018,.018),
              drag_span=(.005,.16,.026,.026,.026),
              drag_gain=(.014,.42,.114,.114,.114),
              drag_leak=(.0,.045,.0022,.0022,.0022),
              drag_reserve=(.002,.08,.006,.006,.006))
# Independent common-wheel correction while stepping sideways. Off for
# every pre-existing checkpoint, for straight rolling and for turning.
CONFIG.update(side_roll_i=(0.,2.5,0.,0.,0.),
              side_roll_leak=(0.,.12,.006,.006,.006),
              side_roll_cap=(.05,.85,.39,.39,.39),
              side_roll_span=(.00052,.003,.00136,.00136,.00136),
              side_roll_ref=(.009,.024,.01576,.01576,.01576),
              side_roll_zero=(-.01,.01,0.,0.,0.),
              side_roll_margin=(0.,.36,.0,.0,.0))
# Estimate the local grade from the loaded wheel edges during a roll.
# During a step the two swinging wheels introduce a much larger error.
# Use a separate dead band and cap for that transient, off by default.
CONFIG.update(coast_brake=(0.,1.,0.,0.,0.),
              coast_gain=(.02,.52,.24,.24,.24),
              coast_drop=(0.,.04,.002,.002,.002),
              grade_min=(.0002,.04,.002,.014,.009),
              grade_span=(.002,.04,.006,.015,.010),
              grade_launch=(0.,34.,0.,0.,0.),
              grade_keep=(0.,1.,0.,0.,0.),
              grade_cross=(-1.4,1.4,0.,0.,0.),
              grade_center=(-.03,.03,0.,0.,0.),
              grade_band=(.002,.05,.016,.016,.010),
              grade_late=(0.,1.5,1.,1.,1.))
# Distribute a bounded part of the lateral effort request over both
# hips instead of changing joint PD gains. All sharing defaults to zero.
CONFIG.update(share_front=(0.,.58,0.,0.,0.),
              share_back=(0.,.48,0.,0.,0.),
              share_rear=(0.,.94,0.,0.,0.),
              share_start=(0.,1.4,1.,1.,1.),
              share_speed=(0.,1.35,.67,.67,.67),
              share_diagonal=(0.,1.,.5,.5,.5),
              share_near=(-.35,1.,.0,.0,.0),
              share_pair=(0.,1.,.35,.35,.35),
              share_swing=(.0,1.35,1.,1.,1.),
              share_limit=(.16,4.5,2.5,2.5,2.5),
              share_rest=(0.,1.6,.12,.12,.12))
# Optional load and footprint corrections for the contact-plane estimate.
CONFIG.update(bank_shift=(-1.8,1.8,0.,0.,0.),
              bank_force=(-5.,5.,0.,0.,0.),
              bank_roll=(-1.5,1.5,0.,0.,0.),
              bank_push=(-.84,.84,0.,0.,0.),
              bank_dwell=(-.48,.48,0.,0.,0.),
              bank_front=(-1.1,1.1,0.,0.,0.),
              bank_lift=(-.13,.13,0.,0.,0.))
# Blend the support target toward an even four-wheel load during gentle
# steps. The legs retain their own swing paths. Higher tilt suppresses the
# blend, preserving the original load transfer when off balance.
CONFIG.update(overlap=(0.,.58,0.,0.,0.),
              overlap_start=(0.,.58,0.,0.,0.),
              overlap_diagonal=(-.24,.24,0.,0.,0.),
              overlap_height=(-.0013,.0013,0.,0.,0.))
# During straight rolling, a bounded right axle speed difference stores
# the integrated heading correction. Both left wheels receive equal
# commands. This keeps the nominal front-right wheel effort low.
CONFIG.update(course_gain=(0.,.24,0.,0.,0.),
              course_forget=(0.,.004,.0001,.0001,.0001),
              course_cap=(.036,.24,.18,.18,.18),
              course_ratio=(.56,1.15,.91,.91,.91),
              course_front=(-.28,.26,0.,0.,0.),
              course_rear=(-.24,.24,0.,0.,0.),
              course_twist=(-.18,.18,0.,0.,0.))
# Adjust contact width one leg at a time. Apply before solving knee
# flexion so that a stance change maintains the requested axle height.
CAMBER=tuple('angle_'+leg for leg in ('fl','fr','hl','hr'))
CONFIG.update({k:(-.066,.094,0.,0.,0.) for k in CAMBER})
# Optionally restore width in a turn as well as during lateral travel.
CONFIG.update(abduct_spin=(0.,1.,0.,0.,0.))
CONFIG.update(axle_entry=(-.35,.86,0.,0.,0.),axle_step=(-.35,.86,0.,0.,0.),
              axle_couple=(.23,.91,.592,.592,.592),axle_pair=(-.5,.82,0.,0.,0.),
              axle_limit=(.001,.016,.008,.008,.008),
              axle_speed=(-.4,.4,0.,0.,0.),axle_front=(-.44,.44,0.,0.,0.),
              axle_loaded=(-.6,.85,0.,0.,0.),axle_slip=(-.72,.6,0.,0.,0.),
              axle_unloaded=(-.6,.95,0.,0.,0.),axle_lean=(-.62,.60,0.,0.,0.))
CONFIG.update(front_delay=(-.26,.36,0.,0.,0.),front_transfer=(-.26,.36,0.,0.,0.),
              front_swing=(-.24,.24,0.,0.,0.),front_symmetry=(0.,1.,0.,0.,0.),
              front_lead=(-.18,.20,0.,0.,0.),front_hold=(-.18,.24,0.,0.,0.),
              front_roll_d=(-.36,.46,0.,0.,0.),front_roll_e=(-.36,.46,0.,0.,0.))
CONFIG.update(support_round=(-.35,1.,0.,0.,0.),support_pulse=(-.4,1.,0.,0.,0.),
              height_s=(-.003,.003,0.,0.,0.),height_c=(-.003,.003,0.,0.,0.),
              height_4s=(-.0016,.0016,0.,0.,0.),height_4c=(-.0016,.0016,0.,0.,0.),
              height_tau=(0.,.6,0.,0.,0.))
CONFIG.update(axial_yield=(0.,.89,0.,0.,0.),axial_peak=(38.,110.,84.,84.,84.),
              axial_prior=(0.,1.,0.,0.,0.),axial_damping=(0.,1.,.52,.52,.52),
              axial_pitch=(0.,.85,.5,.5,.5),axial_limit=(.1,2.4,1.24,1.24,1.24),
              axial_share=(0.,1.,0.,0.,0.))
CONFIG.update(grade_vx=(-.33,.33,0.,0.,0.),grade_vy=(-.28,.28,0.,0.,0.),
              grade_turn_x=(-.55,.55,0.,0.,0.),grade_turn_y=(-.65,.65,0.,0.,0.))
# Brief yaw entry corrections. The gain scales a front/rear abduction
# effort contrast in N m. Additional steering slew may only be reduced.
CONFIG.update(takeoff_turn=(0.,1.,0.,0.,0.),takeoff_duration=(.16,.83,.46,.46,.46),
              takeoff_min=(-1.2,2.1,0.,0.,0.),takeoff_gain=(0.,22.,0.,0.,0.),
              takeoff_damp=(0.,1.,.52,.52,.52),takeoff_target=(0.,1.25,.67,.67,.67),
              takeoff_limit=(.05,3.2,1.73,1.73,1.73),takeoff_y=(-.036,.024,0.,0.,0.),
              takeoff_bias=(-.032,.04,0.,0.,0.),takeoff_slew=(-.18,0.,0.,0.,0.))
# Rolling resistance. All four wheels get the same correction. Under
# sustained high drag, reduce effort even if the body is still pitched.
CONFIG.update(crest_extra=(0.,.56,0.,0.,0.),crest_start=(.006,.04,.014,.014,.014),
              crest_range=(.002,.021,.006,.006,.006),
              crest_drag=(.15,.9,.49,.49,.49))
CONFIG.update(stall_limit=(0.,1.,0.,0.,0.),stall_time=(2.,9.,6.,6.,6.),
              stall_hold=(.28,.68,.36,.36,.36),stall_help=(0.,.055,0.,0.,0.))
# Forward onset. These small changes are added before the torque cap.
CONFIG.update(lead_thigh=(-.005,.005,0.,0.,0.),lead_knee=(-.004,.004,0.,0.,0.),
              lead_span=(.13,.26,.18,.18,.18),lead_front=(-.75,.75,0.,0.,0.))
BALANCE_START=len(CONFIG)
for _key,(_minimum,_maximum,_default) in BALANCE_CONFIG.items():
    CONFIG['balance_'+_key]=(_minimum,_maximum,_default,_default,_default)
BALANCE_END=len(CONFIG)
# Distinguish the first push from subsequent support transfers. Appending
# parameters keeps the prefix in older training artifacts readable.
CONFIG.update(spin_fade_at=(.08,.86,.26,.26,.26),
              spin_fade=(-.8,2.6,0.,0.,0.),
              spin_torso=(-.064,.12,0.,0.,0.),
              spin_drive=(-1.2,4.2,0.,0.,0.))
CONFIG.update(transfer_start=(6.8,10.8,8.15,8.15,8.15),
              transfer_width=(.65,3.0,1.38,1.38,1.38),
              transfer_bias=(-.0075,.0075,0.,0.,0.),
              transfer_spin=(-.05,.065,0.,0.,0.),
              transfer_steer=(-.20,.23,0.,0.,0.),
              transfer_fade=(-1.2,1.6,0.,0.,0.),
              transfer_drive=(-4.1,2.6,0.,0.,0.))
CONFIG.update(transfer_band=(.03,.16,.085,.085,.085),
              transfer_hip=(-.16,.24,0.,0.,0.),
              transfer_wheel=(-4.,9.,0.,0.,0.))
CONFIG.update(steering_reserve=(0.,2.9,0.,0.,0.),
              steering_threshold=(.14,.73,.36,.36,.36),
              steering_side=(-.026,.026,0.,0.,0.))


CONFIG.update({'cushion_start': (-0.22, 0.2, 0.02, 0.02, 0.02), 'cushion_span': (0.05, 0.41, 0.2, 0.2, 0.2), 'cushion_damp': (-0.8, 0.6, 0.0, 0.0, 0.0), 'cushion_filter': (0.0, 0.6, 0.0, 0.0, 0.0), 'cushion_hip': (0.0, 1.6, 1.0, 1.0, 1.0), 'cushion_release': (-0.006, 0.006, 0.0, 0.0, 0.0), 'cushion_bias': (-1.0, 1.0, 0.0, 0.0, 0.0), 'cushion_wide': (0.0, 1.0, 0.0, 0.0, 0.0), 'cushion_shift': (-0.17, 0.17, 0.0, 0.0, 0.0), 'cushion_mix': (0.0, 0.85, 0.0, 0.0, 0.0)})

CONFIG.update({'coast_rate': (-0.48, 0.13, 0.0, 0.0, 0.0), 'coast_lift': (-0.003, 0.003, 0.0, 0.0, 0.0), 'coast_swing': (-0.08, 0.16, 0.0, 0.0, 0.0), 'coast_wave': (-0.22, 0.65, 0.0, 0.0, 0.0), 'coast_height': (-0.45, 0.42, 0.0, 0.0, 0.0), 'coast_force': (-0.38, 0.32, 0.0, 0.0, 0.0), 'coast_stroke': (-0.23, 0.52, 0.0, 0.0, 0.0), 'coast_lead': (-0.06, 0.05, 0.0, 0.0, 0.0), 'coast_threshold': (0.08, 0.6, 0.24, 0.24, 0.24), 'coast_onset': (0.44, 0.96, 0.71, 0.71, 0.71), 'coast_filter': (-0.32, 0.24, 0.0, 0.0, 0.0), 'coast_return': (0.0, 1.0, 1.0, 1.0, 1.0)})

# Turn drift feedback uses the existing integral in the SDK action.
CONFIG.update(recenter_gate=(.32,.87,.56,.56,.56),
              recenter_gain=(0.,.065,0.,0.,0.),
              recenter_hip=(-.12,.12,0.,0.,0.),
              recenter_link=(0.,1.,0.,0.,0.))


# A separate integration range keeps the measured heading when the yaw
# correction is clipped. Zero range retains all earlier controller settings.
CONFIG.update(head_range=(0.,.64,0.,0.,0.),
              head_pose=(0.,1.,0.,0.,0.),
              head_start=(0.,1.,1.,1.,1.),
              head_early=(0.,.1,0.,0.,0.),
              head_max=(.4,1.5,.89,.89,.89),
              head_damp=(0.,1.,0.,0.,0.),
              head_fade=(.16,.94,.57,.57,.57),
              head_cubic=(-.5,.85,0.,0.,0.))
CONFIG.update(line_gain=(0.,7.,0.,0.,0.),
              line_cap=(.005,.16,.05,.05,.05),
              line_leak=(0.,.02,.00017,.00017,.00017),
              line_damp=(0.,2.4,0.,0.,0.),
              line_start=(.2,6.,1.,1.,1.),
              line_entry=(.034,.056,.05,.05,.05),
              line_hold=(.001,.016,.006,.006,.006),
              line_marker=(.003,.050,.016,.016,.016),
              line_bias=(-.002,.002,0.,0.,0.))
CONFIG.update(track_mix=(0.,1.,0.,0.,0.),
              track_wheel=(0.,1.,.5,.5,.5),
              track_scale=(.05,1.2,.39,.39,.39),
              track_steer=(.002,.09,.022,.022,.022),
              track_entry=(.048,.065,.053,.053,.053),
              track_span=(.0008,.009,.003,.003,.003),
              track_clip=(.001,.045,.01,.01,.01),
              track_limit=(.007,.15,.04,.04,.04))
CONFIG.update(flex_hr=(0.,1.,0.,0.,0.),flex_fl=(0.,.88,0.,0.,0.),
              flex_hl=(0.,.65,0.,0.,0.),flex_floor=(0.,3.6,.45,.45,.45),
              flex_front=(.25,5.,2.6,2.6,2.6),flex_left=(.5,6.,3.5,3.5,3.5),
              flex_early=(0.,1.3,.8,.8,.8),flex_air=(0.,1.5,.88,.88,.88),
              flex_speed=(0.,.83,.35,.35,.35),flex_span=(.18,5.4,3.,3.,3.),
              flex_angle=(.020,.15,.084,.084,.084),flex_tilt=(.012,.064,.036,.036,.036),
              flex_across=(-.36,.38,0.,0.,0.),flex_pair=(-.29,.45,0.,0.,0.),
              flex_bias=(-.75,.75,0.,0.,0.),flex_approach=(0.,1.,0.,0.,0.))
CONFIG.update(track_trim=(-.00036,.00036,0.,0.,0.),
              track_noise=(0.,1.,0.,0.,0.),track_bound=(.0001,.045,.011,.011,.011),
              track_error=(0.,1.,0.,0.,0.),track_window=(.00025,.015,.005,.005,.005),
              track_guard=(0.,1.,0.,0.,0.),track_band=(.001,.041,.013,.013,.013),
              track_sense=(0.,1.,0.,0.,0.))
CONFIG.update(spin_keep=(0.,1.,0.,0.,0.),
              spin_retain_pose=(0.,1.,1.,1.,1.),
              spin_maximum=(.035,.16,.14,.14,.14))
CONFIG.update(line_down=(0.,.012,0.,0.,0.),line_force=(1.9,3.35,2.52,2.52,2.52),
              line_span=(.035,1.,.26,.26,.26),line_front=(0.,1.,.5,.5,.5),
              line_drag=(0.,1.,1.,1.,1.),line_width=(.034,.056,.049,.049,.049),
              line_yaw=(.001,.045,.006,.006,.006),line_track=(0.,1.,0.,0.,0.))
# Slowly adapt the lateral stance to a sustained difference in support
# between the two sides. Default is exactly disabled for all older actors.
CONFIG.update(trim_roll=(0.,1.,0.,0.,0.),trim_center=(.005,.020,.0106,.0106,.0106),
              trim_gain=(.001,.026,.005,.005,.005),trim_gap=(0.,.007,.0016,.0016,.0016),
              trim_span=(.004,.019,.009,.009,.009),trim_hip=(-.026,.026,0.,0.,0.),
              trim_width=(-.026,.026,0.,0.,0.),trim_load=(-.106,.106,0.,0.,0.),
              trim_sag=(-.037,.092,0.,0.,0.),trim_lift=(-.0009,.0012,0.,0.,0.),
              trim_round=(-.132,.191,0.,0.,0.),trim_hold=(-.024,.026,0.,0.,0.),
              trim_push=(-.017,.026,0.,0.,0.),trim_limit=(0.,1.,1.,1.,1.))
# The scalar correction only changes speed along (-c,1,-c,1). For lateral
# motion c is at most .55. Its dot product with front and diagonal wheel
# modes vanishes, as does the sum of its side projection and its mean
# times (1+c)/(1-c). This leaves the stored steering integral unchanged.
HUB_SIZE=126
HUB_KEYS=tuple('hub_weight_%03d'%j for j in range(HUB_SIZE))
CONFIG.update(hub_gain=(0.,1.4,0.,0.,0.),hub_limit=(.005,.11,.055,.055,.055))
CONFIG.update({k:(-4.,4.,0.,0.,0.)for k in HUB_KEYS})

def hub_features(obs,action,scale):
    # All joint positions here are offsets from the same nominal stance.
    offset=obs[:,9:21]
    vel=obs[:,25:37]*20.
    before=obs[:,41:53]*scale[:,:12]
    now=action[:,:12]*scale[:,:12]
    wheel=obs[:,37:41]*20.
    last=obs[:,53:57]*5.
    planned=action[:,12:16]*5.
    tau=80.*(now-offset)-2.*vel
    # The front right leg has indices 3,4,5. The knee approximately
    # estimates ground contact. The measured velocity contains noise.
    load=((-tau[:,5:6]-.27)/2.95).clamp(0.,1.)
    qx=offset[:,::3]
    angle=.05+.25*(qx[:,0:1]-qx[:,1:2]+qx[:,2:3]-qx[:,3:4])
    entering=((.161-angle)/.072).clamp(0.,1.)
    # 1 + 3 + 2 + 2 + 5*4 + 3*12 = 64 observable terms.
    a=torch.cat((torch.ones_like(load),obs[:,:3]*34.,obs[:,3:5]*75.,load,entering,
                 wheel*2.7,planned*2.7,(planned-last)*21.,(planned-wheel)*12.,
                 (last-wheel)*12.,vel*2.3,(now-before)*126.,tau*.31),1).clamp(-4.,4.)
    # Additional interactions with inferred load and stance opening.
    # 17 wheel and rate terms + 14 angle, speed and torque terms.
    b=torch.cat((a[:,1:6],a[:,16:28],a[:,31:37],a[:,43:48],a[:,55:58]),1)
    return torch.cat((a,b*(load-.5)*2.,b*entering),1)

def hub_adjust(obs,action,scale,p,side):
    features=hub_features(obs,action,scale)
    weights=torch.cat([p[k]for k in HUB_KEYS],1)
    vx,vy,wz=obs[:,6:9].split(1,dim=1)
    c=p['x_center']
    valid=(vx.abs()+wz.abs()<.0005)&(c>=0.)&(c<=.55)
    fade=smooth((vy-.034)/.012)*smooth((.074-vy)/.016)
    tilt=obs[:,3:5].square().sum(1,True)
    fade=fade*smooth((.0144-tilt)/.009)
    cmd=(features*weights).sum(1,True)*p['hub_gain']
    cap=p['hub_limit']
    extra=torch.maximum(-cap,torch.minimum(cap,cmd))*fade
    prev=5.*obs[:,53:57]
    goals=5.*action[:,12:16]
    delta=((goals-prev)*side).mean(1,True)
    # Respect both the per-tick steering slew limit and the maximum
    # correction. An over-limit prior can only be moved toward the bound.
    q=.5*(1.+c)
    upper=(delta+.18).clamp_min(0.)/q.clamp_min(.5)
    lower=(delta-.18).clamp_max(0.)/q.clamp_min(.5)
    constrained=torch.maximum(lower,torch.minimum(upper,extra))
    mode=.5*((1.-side)-(1.+side)*c)
    corrected=action[:,12:16]+mode*(.2*constrained)
    wheels=torch.where(valid&(p['hub_gain']>0.),corrected,action[:,12:16])
    return torch.cat((action[:,:12],wheels),1)

# Extra yaw support engages while the stance changes. The settings
# control estimated torque, yaw damping and the two sides of a smooth
# window tied to the original phase observer. No arrival time, terrain
# information, recording or simulator state enters the policy.
CONFIG.update(pivot_on=(.24,1.06,.68,.68,.68),
              pivot_off=(1.11,2.21,1.82,1.82,1.82),
              pivot_width=(.12,.55,.29,.29,.29),
              pivot_twist=(-.012,.015,0.,0.,0.),
              pivot_steer=(-.41,.63,0.,0.,0.),
              pivot_brake=(-.17,.33,0.,0.,0.),
              pivot_angle=(-.41,.49,0.,0.,0.),
              pivot_rear=(0.,.73,0.,0.,0.),
              pivot_press=(.32,4.32,2.4,2.4,2.4),
              pivot_couple=(-.66,.94,0.,0.,0.),
              pivot_guard=(0.,1.,0.,0.,0.),
              pivot_load=(6.13,8.56,7.04,7.04,7.04),
              pivot_rise=(-.017,.027,0.,0.,0.),
              pivot_push=(-.49,.56,0.,0.,0.),
              pivot_hint=(0.,1.,.54,.54,.54))

# Relief while rolling, given a compact hind stance.
CONFIG.update(ease_open=(.033,.055,.041,.041,.041),
              ease_width=(.003,.019,.008,.008,.008),
              ease_fl=(-.22,.66,0.,0.,0.),
              ease_fr=(-.22,.66,0.,0.,0.),
              ease_hl=(-.22,.66,0.,0.,0.),
              ease_hr=(-.22,.66,0.,0.,0.),
              ease_roll=(-.014,.014,0.,0.,0.),
              ease_tilt=(.017,.068,.032,.032,.032),
              ease_x=(-.036,.035,0.,0.,0.))
# Smooth abrupt leg corrections during step entry and continuous motion.
CONFIG.update(compliance_fl=(0.,.88,0.,0.,0.),compliance_hr=(0.,.88,0.,0.,0.),
              compliance_left=(0.,.49,0.,0.,0.),compliance_cross=(-.47,.72,0.,0.,0.),
              compliance_front=(.86,5.2,3.23,3.23,3.23),
              compliance_rear=(.05,3.6,.67,.67,.67),compliance_bias=(-.68,.71,0.,0.,0.),
              compliance_speed=(0.,.91,.54,.54,.54),compliance_clip=(.18,3.9,1.54,1.54,1.54),
              compliance_air=(0.,1.,.64,.64,.64),compliance_early=(0.,1.,.43,.43,.43),
              compliance_hold=(0.,1.,.56,.56,.56),compliance_mix=(0.,1.,.51,.51,.51),
              compliance_rate=(-.03,.21,0.,0.,0.),compliance_prior=(-.055,.35,0.,0.,0.),
              compliance_side=(-.06,.33,0.,0.,0.),compliance_load=(0.,1.,.26,.26,.26),
              compliance_limit=(.0006,.014,.007,.007,.007))

# Finite lateral entry. The unmodified model has zero gains.
CONFIG.update(
    depart_early=(-.18,.85,0.,0.,0.),depart_middle=(-.24,1.16,0.,0.,0.),
    depart_end=(-.24,.91,0.,0.,0.),depart_rate=(-.32,.51,0.,0.,0.),
    depart_damp=(-.16,.37,0.,0.,0.),depart_odometry=(-.23,.42,0.,0.,0.),
    depart_spin=(-.38,.39,0.,0.,0.),depart_arm=(.0,.28,.047,.047,.047),
    depart_fade=(.57,1.,.96,.96,.96),depart_stance=(-.014,.014,0.,0.,0.),
    depart_relief=(.0,.85,0.,0.,0.),depart_threshold=(1.,7.,4.,4.,4.),
    depart_roll=(-.17,.17,0.,0.,0.),depart_lift=(-.0016,.004,0.,0.,0.),
    depart_bound=(.002,.062,.034,.034,.034),depart_share=(-.18,.19,0.,0.,0.),
    depart_slip=(-.3,.59,0.,0.,0.),depart_trim=(-.033,.042,0.,0.,0.))

CONFIG.update(
    depart_i_entry=(0.,1.,0.,0.,0.),depart_i_gap=(-.004,.029,.012,.012,.012),
    depart_i_band=(.002,.026,.009,.009,.009),depart_i_decay=(0.,.052,0.,0.,0.),
    depart_i_scale=(.83,1.15,1.,1.,1.),depart_i_base=(0.,.69,0.,0.,0.),
    depart_i_gamma=(.11,.5,.27,.27,.27),depart_i_early=(0.,.72,.24,.24,.24),
    depart_i_load=(-.022,.027,0.,0.,0.),depart_i_roll=(-.39,.39,0.,0.,0.),
    depart_i_flex=(-.33,.34,0.,0.,0.),depart_i_contact=(.0,.0053,0.,0.,0.))

# Initial heading correction, active on isolated positive yaw commands
# while no steady-state lateral odometry is being stored.
CONFIG.update(
    arc_enable=(0.,1.,0.,0.,0.),arc_dead=(-.012,.046,.013,.013,.013),
    arc_band=(.002,.05,.017,.017,.017),arc_leak=(0.,.053,.004,.004,.004),
    arc_cap=(.14,.7,.38,.38,.38),arc_on=(.06,1.13,.31,.31,.31),
    arc_width=(.12,.83,.41,.41,.41),arc_end=(1.4,2.6,2.25,2.25,2.25),
    arc_off=(.11,.83,.37,.37,.37),arc_hold=(0.,1.,.68,.68,.68),
    arc_stance=(-.012,.012,0.,0.,0.),arc_roll=(-.009,.009,0.,0.,0.),
    arc_leg=(-.012,.012,0.,0.,0.),arc_brake=(0.,.94,0.,0.,0.),
    arc_drive=(-.38,.55,0.,0.,0.),arc_rate=(-.05,.12,0.,0.,0.),
    arc_air=(0.,1.,.42,.42,.42),arc_front=(-.45,.56,0.,0.,0.),
    arc_rear=(-.45,.56,0.,0.,0.),arc_slip=(0.,.81,0.,0.,0.))


KEYS=tuple(CONFIG)

def transfer_damping(weight,error,band,hip,wheel):
    """Counter exceptional body rates during the first changes of support."""
    excess=(error.abs()-band).clamp(0.,.125)
    effort=weight*error.sign()*excess*smooth(excess/.035)
    return (effort*hip).clamp(-.012,.012),(effort*wheel).clamp(-.46,.46)

def support_fraction(obs,prev,scale,front,start,width):
    """Estimate extra support effort from the last command and leg encoders.

    Combine knee and hip moments in the opposing front and rear frames.
    This is a dimensionless gain for the brief turn entry. It does not
    need a payload estimate, ground truth contact forces or a new sensor.
    """
    qerr=prev[:,:12]*scale[:,:12]-obs[:,9:21]
    pd=80.*qerr-40.*obs[:,25:37]
    effort=-(front*(pd[:,2::3]-.5*pd[:,1::3])).sum(1,True)
    return smooth((effort-start)/width)

def turn_transfer(elapsed,entry_weight,error,fade_at,fade,torso,drive):
    """A bounded correction after launch with no extra controller state."""
    gain=smooth((elapsed-fade_at)/.32)
    # Each output vanishes when the compact stance is established.
    # Use the same measured yaw rate for hip and wheel corrections.
    signal=entry_weight*gain*error.clamp(-.105,.105)
    return (-signal*fade,(signal*torso).clamp(-.011,.011),
            (signal*drive).clamp(-.36,.36))
def param_table():
    return torch.tensor(list(CONFIG.values()),dtype=torch.float32).T.contiguous()
def smooth(x):
    x=x.clamp(0.,1.)
    return x*x*(3.-2.*x)
def smoother(x):
    x=x.clamp(0.,1.)
    return x*x*x*(10.+x*(-15.+6.*x))

def motion_parameters(x,y,yaw,walk,part):
    """Interpolate rolling and stepping with exact full-step endpoints.

    In float32, x + (y - x) need not equal y. That roundoff couples
    a separately trained forward adjustment to a pure lateral or yaw
    trajectory. At full weight use the stepping parameters directly.
    Preserve the original interpolation for partial activation.
    """
    step=(1.-part)*y+part*yaw
    mixed=x+walk*(step-x)
    return torch.where(walk>=1.,step,mixed)

def course_wheels(wheels):
    """Rolling signature in rad/s. Also require a quantized leg history."""
    return ((wheels[:,0:1]==wheels[:,2:3]) &
            ((wheels[:,1:2]-wheels[:,3:4]).abs()<.49) &
            (wheels.mean(1,True)<-.018))

def official_net():
    import onnx
    if hashlib.sha256(POLICY.read_bytes()).hexdigest()!=POLICY_SHA256:
        raise ValueError('Expected the pinned official S10 policy')
    arrays = {n.name:torch.from_numpy(onnx.numpy_helper.to_array(n).copy()) for n in onnx.load(POLICY).graph.initializer}
    net=nn.Sequential(nn.Linear(57,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
                      nn.Linear(256,128),nn.ELU(),nn.Linear(128,16))
    net.load_state_dict({k.removeprefix('actor.'):v for k,v in arrays.items()})
    return net.eval().requires_grad_(False)

class Stride(nn.Module):
    def __init__(self,prior='models/prior/inverse7.pt',adaptive=False):
        super().__init__()
        self.turn_balance=Balance() if adaptive else None
        self.inverse=load_prior(prior)
        self.adaptive=adaptive
        self.register_buffer('side',torch.tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('front',torch.tensor([[1.,1.,-1.,-1.]]))
        self.register_buffer('diag',self.side*self.front)
        self.register_buffer('zero',torch.tensor(DEFAULT[TO_POLICY]).reshape(1,16))
        self.register_buffer('scale',torch.tensor(SCALE[TO_POLICY]).reshape(1,16))
        self.register_buffer('look',torch.tensor([[[-.02],[0.],[.02]]]))
        # Least varying leg-command direction fitted on the turning
        # development set. It mostly couples the FL and HR upper legs.
        direction=torch.tensor([[.0573,.665,.1835,-.0388,.0119,.0398,
                                  -.0311,-.0462,-.0051,.051,.6935,.1759]])
        self.register_buffer('pair_mode',direction/direction.norm())
        # A separate pitch mode has low variance in lateral translation.
        # Used only after entry, when the legs have assumed this stance.
        track=torch.tensor([[-.0037,-.7353,-.3347,-.0015,-.0241,-.008,
                             -.0231,.5277,.2279,.0164,.1157,.0441]])
        self.register_buffer('side_mode',track/track.norm())
        self.register_buffer('turn_units',torch.tensor([[0.,1.,4.,0.,16.,64.,0.,256.,1024.,0.,4096.,16384.]]))
        self.register_buffer('turn_pattern',torch.tensor([[3.,0.,0.,1.,0.,0.,2.,0.,0.,3.,0.,0.]]))
        # A distinct prefix prevents carrying the heading/translation
        # error from a previous turn into lateral load compensation.
        self.register_buffer('trim_pattern',torch.tensor([[0.,0.,0.,2.,0.,0.,1.,0.,0.,0.,0.,0.]]))

        self.register_buffer('arc_pattern',torch.tensor([[1.,0.,0.,2.,0.,0.,3.,0.,0.,1.,0.,0.]]))
        self.register_buffer('opening_pattern',torch.tensor([[2.,0.,0.,3.,0.,0.,1.,0.,0.,2.,0.,0.]]))
        self.stride_amplitude=.065  # rad/s per differential rolling component

    def read_turn(self,old,pattern=None):
        if pattern is None:pattern=self.turn_pattern
        levels=old*LEG_GRID
        digits=levels-4.*torch.floor(levels*.25)
        valid=(digits[:,::3]==pattern[:,::3]).all(1,True)
        valid=valid&((levels==levels.round()).all(1,True))
        code=(digits*self.turn_units).sum(1,True)
        return valid,code/32767.5-1.

    def retain_turn(self,legs,current,pattern=None):
        if pattern is None:pattern=self.turn_pattern
        whole=((current.clamp(-1.,1.)+1.)*32767.5).round()
        raw=torch.floor(whole/self.turn_units.clamp_min(1.))
        value=raw-4.*torch.floor(raw*.25)
        digit=torch.where(self.turn_units>0.,value,pattern)
        return (4.*((legs*LEG_GRID-digit)*.25).round()+digit)/LEG_GRID

    def odometry(self,obs,old,wx,wy,omega,height):
        """Planar odometry using the supporting legs, in the base frame.

        Compute y velocity at each contact by differentiating the leg
        geometry and adding the roll and turn terms. Estimate the load
        from the last position setpoint and the nominal knee PD gains.
        Swing legs receive low or zero weight. This uses only SDK inputs.
        """
        theta=obs[:,9:21]+self.zero[:,:12]
        vel=obs[:,25:37]*20.
        knee_tau=80.*(old[:,2:12:3]-theta[:,2::3])-2.*vel[:,2::3]
        weight=(-self.front*knee_tau-.15).clamp(0.,6.).square()
        sh=theta[:,1::3].sin()
        sk=(theta[:,1::3]+theta[:,2::3]).sin()
        x=self.front*.2277+.18*(sh+sk)
        vz=.18*((sh+sk)*vel[:,1::3]+sk*vel[:,2::3])
        vy=height*(vel[:,::3]-wx)-omega*x-vz*theta[:,::3].sin()
        y=self.side*(.0574+.142291*theta[:,::3].cos())-height*theta[:,::3].sin()
        # The wheel spin is measured with respect to the shank, so include
        # the two pitch joint rates as well as motion of the axle.
        dha,dk=vel[:,1::3],vel[:,2::3]
        axle=.18*(theta[:,1::3].cos()*dha+(theta[:,1::3]+theta[:,2::3]).cos()*(dha+dk))
        vx=height*wy+omega*y-axle-.081*(obs[:,37:41]*20.+dha+dk)
        denom=weight.sum(1,True).clamp(min=.1)
        return (vx*weight).sum(1,True)/denom,(vy*weight).sum(1,True)/denom
    def grade(self,obs):
        """Approximate the floor tangent without using a terrain label.

        Project the outer wheel edges on world up, then fit their front
        and side contrasts to horizontal distances in base coordinates.
        This is only an estimate during swing. The caller limits the
        response to this signal and only uses it for mild inclinations.
        """
        q=obs[:,9:21]+self.zero[:,:12]
        ab=q[:,::3]
        thigh=q[:,1::3]
        shin=thigh+q[:,2::3]
        reach=.18*(thigh.cos()+shin.cos())
        x=self.front*.2277+.18*(thigh.sin()+shin.sin())
        y=self.side*(.0574+.142291*ab.cos())-reach*ab.sin()
        z=-reach*ab.cos()-.142291*self.side*ab.sin()
        height=-x*obs[:,3:4]-y*obs[:,4:5]-z*obs[:,5:6]
        def differences(v):
            return (v*self.front).mean(1,True),(v*self.side).mean(1,True)
        xf,xs=differences(x)
        yf,ys=differences(y)
        hf,hs=differences(height)
        det=(xf*ys-xs*yf).clamp_min(.009)
        return ((hf*ys-hs*yf)/det).clamp(-.05,.05),((hs*xf-hf*xs)/det).clamp(-.05,.05)

    def forward(self,obs,parameters):
        # A row of parameters for each observation, broadcastable over legs.
        p=dict(zip(KEYS,parameters.split(1,dim=1)))
        vx,vy,wz=obs[:,6:9].split(1,dim=1)
        wx,wy,omega=(obs[:,:3]*4.).split(1,dim=1)
        r,pitch=-obs[:,4:5],obs[:,3:4]
        prev=obs[:,41:]
        old=self.zero+self.scale*prev
        wheels=old[:,12:]
        S,F,D=self.side,self.front,self.diag
        # A smooth transition to rolling at zero lateral and angular speed.
        activity=vy.abs()+.82*wz.abs()
        step=smooth(activity/.022)
        # Measure the previous differential motion. The factory policy has no
        # such phasing, so acquire a common startup phase after a mode change.
        amplitude=self.stride_amplitude*p['quadrature'] if self.adaptive else self.stride_amplitude
        c=(wheels*D).mean(1,True)/amplitude
        s=(wheels*F).mean(1,True)/amplitude
        rad=(c*c+s*s+1e-12).sqrt()
        feedback=(p['loop']>.0001)&(step>.999)&(activity>.022)
        active=(rad<1.01)&((rad>.004)|(feedback&(rad>.001)))
        start=p['initial_phase']*(2.*math.pi)
        if self.adaptive:
            last=prev[:,:12]*LEG_GRID
            marked=(last-last.round()).abs().amax(1,True)==0.
            # In a straight roll the two right wheel commands may be
            # deliberately unequal. Do not interpret this as step phase.
            rolling_pair=marked&course_wheels(wheels)
            active=active&(~rolling_pair)
            course=smooth((vx-.012)/.022)*(1.-step)*smooth(p['course_gain']/.01)
            old_bias=(wheels[:,1:2]-wheels[:,3:4])*.5*rolling_pair.float()
            steer_i=(1.-p['course_forget'])*old_bias-p['course_gain']*omega.clamp(-.075,.075)
            steer_i=torch.maximum(-p['course_cap'],torch.minimum(p['course_cap'],steer_i))
            still=marked&(prev[:,:12].abs().amax(1,True)>.04)&(rad<.001)
            narrowed=(obs[:,9:21:3]*S).mean(1,True)
            restart=still.float()*smooth((narrowed-.040)/.069)*feedback.float()
            start=start+(2.*math.pi)*restart*p['rejoin_phase']
        c=torch.where(active,c/rad,-start.sin())
        s=torch.where(active,s/rad,start.cos())
        if self.adaptive:
            duration=torch.maximum(p['entry'],p['rise'])
            # The two modal wheel commands have zero sum and zero steering
            # moment. Their angle carries phase. For a feedback policy the
            # radius first tracks stance entry, then the bounded integral
            # of the observed velocity error. No extra SDK state is needed.
            previous=torch.where(active,rad,.46*restart*p['rejoin'])
            progress=torch.where(feedback,previous/.46,previous)
            progress=torch.minimum(progress+.02/duration,step)
            # While the feet are narrowing the phase radius already records
            # time. Use the nearest 20 ms tick for time and a small fraction
            # of the tick for accumulated angle. The two neighboring codes
            # stay separated by 20% of a tick. No extra SDK input is needed.
            lateral_heading=feedback&(p['head_range']>.035)&(vy>.024)
            lateral_heading=lateral_heading&((vx.abs()+wz.abs())<.004)&(p['side_integral']>.99)
            steps=(duration*50.).round().clamp_min(2.)
            timing=previous*(steps/.46)
            stamp=timing.round()
            subclock=(timing-stamp)*2.5
            timed=torch.where(active,stamp,torch.zeros_like(stamp))
            start_progress=((timed+1.)/steps).clamp(0.,1.)
            progress=torch.where(lateral_heading,start_progress,progress)
            gait=smooth(progress*duration/p['rise'])
            # First let diagonal support alternate, then narrow the stance
            # as each pair of feet can move without bearing full load.
            entry=smooth((progress-.06)/.94)*step+1.-step
            hip=p['abias']+entry*(p['hip']-p['abias'])
            p['height']=p['start_z']+entry*(p['height']-p['start_z'])
            p['height']=p['height']+(1.-entry)*step*p['entry_height']
            p['bias']=p['bias']*entry
            p['hip']=hip
            # The initial foot separation is larger than in a settled
            # turn. Choose separate timing and body biases while the
            # supporting wheels move in. No simulator state is required.
            first=(1.-entry)*step
            mid=4.*entry*first
            p['freq']=(p['freq']+first*p['onset_freq']).clamp(.65,2.85)
            p['rate']=(p['rate']+first*p['onset_rate']).clamp(.1,.995)
            # Pure rolling uses a smaller valid slew limit than stepping.
            # An inactive onset term must never raise the calibrated cap.
            base_cap=p['ratecap']
            p['ratecap']=torch.maximum(base_cap.clamp_max(.006),
                (base_cap+first*p['onset_cap']).clamp_max(.126))
            p['hip']=p['hip']+mid*p['onset_center']
            p['bias']=p['bias']+first*p['onset_level']
            p['pitch']=p['pitch']+first*p['onset_pitch']
            p['lead']=p['lead']+first*p['onset_lead']+mid*p['onset_lag']
            p['shift']=p['shift']+first*p['onset_shift']
            p['shift_f']=p['shift_f']+first*p['onset_front']
            p['width']=(p['width']+first*p['onset_width']).clamp(.085,.69)
            ready=previous>=.49
            old_i=torch.where(ready,(previous-.745)/.245,torch.zeros_like(rad))
            # The integration bound is independent of the tracking gain.
            # With gravity projected onto the body axes, yaw rate is the
            # projection onto global vertical, excluding the local roll axis.
            g_y,g_z=obs[:,4:5],obs[:,5:6]
            yaw_world=-(g_y*wy+g_z*omega)/(g_y*g_y+g_z*g_z).clamp_min(.69)
            yaw_seen=omega+p['head_pose']*(yaw_world-omega)
            start_state=torch.where(active&marked,subclock,torch.zeros_like(subclock))
            heading=torch.where(ready,old_i,start_state).clamp(-1.,1.)
            theta_limit=p['head_range'].clamp_min(.05)
            kp=p['loop']*50.*theta_limit/p['limit'].clamp_min(.001)
            old_correction=kp*heading
            old_correction=old_correction*(1.+p['head_cubic']*(1.-heading.abs()))
            old_i=torch.where(lateral_heading&ready,old_correction.clamp(-1.,1.),old_i)
            odom_x,odom=self.odometry(obs,old,wx,wy,omega,p['height'])
            slope,cross=self.grade(obs)
            grade_gate=smooth((slope.abs()-p['grade_min'])/p['grade_span'])
            # Wind-up is especially visible during the first steps, before
            # the rolling feedback is established. Hand it the same sign of
            # compensation when the initial stance change is complete.
            uphill=(p['grade_launch']*slope*grade_gate).clamp(-.72,.72)*feedback.float()
            share=vy.abs()/(vy.abs()+.82*wz.abs()).clamp(min=.0001)
            translate=share*(1.-p['side_integral'])
            # In a sideways walk the two independent error states govern
            # heading and speed. The phase radius carries one of them. The
            # second is the combination of mean and differential wheel
            # commands unaffected by the slip correction below for c<=.55.
            common0=-(vx*p['x_gain']+p['ff_x']*vy)/.081
            ratio=(1.+p['x_center'])/(1.-p['x_center']).clamp_min(.45)
            # During a sidestep the mean velocity and steering already
            # carry a lateral speed integral. Remove the known common-mode
            # offset before reading it. The offset tracks fore-aft drift
            # independently, using only rolling and joint kinematics.
            roll_active=smooth((share-.86)/.12)*smooth((vy-.022)/.014)
            roll_active=roll_active*feedback.float()*smooth(p['side_roll_i']/.07)
            prior_x=(prev[:,:12]*self.scale[:,:12]*self.side_mode).sum(1,True)
            roll_state=((prior_x-p['side_roll_ref'])/p['side_roll_span']).clamp(-1.,1.)*ready.float()
            error_x=(odom_x-vx-p['side_roll_zero']).clamp(-.11,.11)
            next_x=((1.-p['side_roll_leak'])*roll_state+
                    p['side_roll_i']*error_x/p['side_roll_cap']).clamp(-1.,1.)*ready.float()
            initial=(-uphill*p['grade_keep']/p['side_roll_cap']).clamp(-1.,1.)
            next_x=next_x+(~ready).float()*initial
            def wheel_bias(value):
                mag=value.abs()
                dead=p['side_roll_margin']
                return roll_active*p['side_roll_cap']*value.sign()*(mag-dead).clamp_min(0.)/(1.-dead)
            old_turn=(wheels*S).mean(1,True)+ratio*(wheels.mean(1,True)-common0)
            old_turn=old_turn-ratio*wheel_bias(roll_state)
            limit=p['side_cap']
            linear=p['side_speed']*p['side_hold']
            desired=(1.-linear)*(wz-omega)+linear*(vy-p['estimate']*odom)
            memory=(1.-p['side_leak'])*old_turn+p['side_gain']*desired
            memory=memory.clamp(-limit,limit)
            start_memory=(progress>=.9999).float()*(~ready).float()*p['side_project']
            memory=memory*(1.-start_memory)
            blend=p['side_hold']*share*(ready.float()+start_memory)*feedback.float()
            # The sign of the estimated velocity error determines whether
            # the additional swing clearance is needed under load.
            old_speed=(old_turn/limit).clamp(-1.,1.)
            need=(old_i+linear*(old_speed-old_i))*vy.sign()
            assist_share=translate+linear*(share-translate)
            assist=smooth((need-p['assist_start'])/p['assist_range'])*feedback.float()*ready.float()*assist_share
            # When steering alone fails to achieve the angular command,
            # transfer more load before rotating the support pair.
            lag=old_i*wz.sign()
            help_turn=smooth((lag-p['turn_start'])/p['turn_range'])*feedback.float()*ready.float()*(1.-share)
            # Sustained steering effort can accompany a displaced payload.
            # Shift the support polygon gradually, primarily during swing,
            # using the filtered yaw tracking error available on board.
            center=smooth((lag-p['spin_threshold'])/.23)*feedback.float()*ready.float()*(1.-share)
            p['bias']=p['bias']+center*p['spin_bias']
            p['load']=p['load']+center*p['spin_support']
            p['lift']=(p['lift']+p['extra_lift']*assist+p['turn_lift']*help_turn).clamp(.0006,.016)
            p['extend']=(p['extend']+p['extra_extend']*assist+p['turn_extend']*help_turn).clamp(-.012,.012)
            p['bias']=p['bias']+p['extra_bias']*assist
            p['load']=p['load']+p['extra_load']*assist
            # If one wheel remains loaded through swing, lateral steps
            # can pivot around it. Relieve the asymmetric load in that
            # condition. Only onboard sensors and previous actions are
            # used. Keep the original stance ramp during gait acquisition.
            bend=(obs[:,9:21:3]*F).mean(1,True)
            spread=(obs[:,9:21:3]*S).mean(1,True)
            walking_side=(share+(1.-share)*p['abduct_spin'])*feedback.float()*ready.float()
            roll_excess=(r.abs()-.027).clamp_min(0.)
            narrow_error=(spread-p['abreast']).clamp_min(0.)
            open_hips=(p['abduct_gain']*narrow_error+
                       p['abduct_roll']*roll_excess).clamp(0.,.041)*walking_side
            p['load']=p['load']+p['abduct_load']*(open_hips/.041)
            slip=(omega-wz).abs()+p['balance_bend']*(bend.abs()-.018).clamp_min(0.)
            slip=slip+p['balance_width']*(spread-.150).clamp_min(0.)
            rebalance=smooth((slip-p['balance_start'])/p['balance_range'])*share*feedback.float()*ready.float()
            p['load']=p['load']+rebalance*p['balance_load']
            p['lowpass_knee']=p['lowpass_knee']+rebalance*p['balance_filter']
            p['lift']=(p['lift']+rebalance*p['balance_lift']).clamp(.0006,.016)
            p['yaw_d']=p['yaw_d']+rebalance*p['balance_yaw']
            p['sag']=(p['sag']+p['extra_sag']*assist).clamp(.68,1.20)
            p['k_bias']=(p['k_bias']+p['extra_flex']*assist).clamp(-.07,.06)
            p['y_gain']=(p['y_gain']+p['extra_gain']*assist).clamp(.0,2.6)
            p['lift_soft']=p['lift_soft']*(1.-p['extra_soft']*assist)
            p['lift_front']=p['lift_front']*(1.-p['extra_soft']*assist)
            # Heavy lateral loading can delay the swing until after
            # weight transfer. Respond to persistent tracking error by
            # shortening the filter and recovering stance force earlier.
            p['lowpass_knee']=(p['lowpass_knee']+p['extra_filter']*assist).clamp(0.,.72)
            p['fr_extend_soft']=p['fr_extend_soft']*(1.-p['extra_extension']*assist)
            p['offset']=p['offset']+p['extra_offset']*assist
            error=translate*(vy-p['estimate']*odom)+(1.-translate)*(wz-omega)
            lateral_memory=share*p['side_integral']
            threshold=.2+lateral_memory*p['side_peak']
            decay=p['leak']*(1.-lateral_memory*p['side_retain'])
            signal=((1.-decay)*old_i+p['loop']*error.clamp(-threshold,threshold)/p['limit']).clamp(-1.,1.)
            signal=torch.where(ready,signal,torch.zeros_like(signal))
            speed_cap=p['head_max']
            aim=torch.maximum(-speed_cap,torch.minimum(speed_cap,wz-yaw_seen))
            sample=torch.where(ready,aim,aim*p['head_start'])
            next_heading=((1.-decay)*heading+.02*sample/theta_limit).clamp(-1.,1.)
            correction=kp*next_heading
            correction=correction*(1.+p['head_cubic']*(1.-next_heading.abs()))
            full=correction.clamp(-1.,1.)*p['limit']
            # A small measured-rate term can damp the entry transient while
            # the original lateral controller is still acquiring its gait.
            early=full+p['head_damp']*aim
            maximum=p['head_early']
            early=torch.maximum(-maximum,torch.minimum(maximum,early))
            start_weight=smooth((progress-p['head_fade'])/(1.-p['head_fade']))
            command_heading=torch.where(ready,full,early*start_weight)
            boost=torch.where(feedback,signal*p['limit'],torch.zeros_like(signal))
            boost=torch.where(lateral_heading,command_heading,boost)
            # A prolonged positive correction during leftward travel
            # can coincide with one front wheel never lifting. Relieve
            # the correction that would further pin that contact.
            stuck_yaw=smooth((old_i-.23)/.39)*share*feedback.float()*ready.float()*p['side_integral']
            p['yaw_d']=p['yaw_d']*(1.-stuck_yaw*p['side_relax'])
            p['load']=p['load']+stuck_yaw*p['side_support']
            lift_front=stuck_yaw*p['side_lift']
            radius=torch.where(feedback,torch.where(progress>=.9999,.745+.245*signal,.46*progress),progress)
            # At the last startup tick switch to the larger phase radius,
            # retaining the accumulated angle through the change of scale.
            entry_radius=.46*(progress+.40*next_heading/steps)
            head_radius=torch.where(progress>=.9999,.745+.245*next_heading,entry_radius)
            radius=torch.where(lateral_heading,head_radius,radius)
            vy_cmd=vy+boost*translate+step*p['y_damp']*(vy-odom).clamp(-.12,.12)
            vy_cmd=vy_cmd+blend*p['side_speed']*p['side_speed_limit']*memory/limit
            vy_cmd=vy_cmd-stuck_yaw*p['side_reduce']*(vy_cmd-vy).clamp_min(0.)
            vy_cmd=vy_cmd-p['abduct_slow']*(open_hips/.041)*(vy_cmd-vy).clamp_min(0.)
            vy_cmd=vy_cmd+p['turn_sway']*help_turn*wz.sign()
            # During a spin, payload and grip can create persistent
            # translation. Correct the common lateral component, bounded
            # independently of the front and rear steering stroke.
            recenter=p['spin_lat']+p['spin_pitch']*(pitch+.0035)+p['spin_load']*old_i
            vy_cmd=vy_cmd+recenter.clamp(-.018,.018)*(1.-share)*step*ready.float()
            # Wheel modes already control cadence, yaw and rolling. Use
            # the mean setpoint along a low-variance diagonal pitch mode
            # as a bounded slow correction. Its value comes only from
            # the SDK previous-action slots, never simulator velocity.
            enable=smooth((.20-share)/.19)*smooth((wz.abs()-.025)/.012)
            enable=enable*smooth(p['spin_drift']/.11)*feedback.float()
            prior_pitch=(prev[:,:12]*self.scale[:,:12]*self.pair_mode).sum(1,True)
            state=((prior_pitch-p['spin_ref'])/p['spin_span']).clamp(-1.,1.)
            # Replace the readback of the pitch projection when the
            # explicit integral is enabled. Accept only the marked format.
            retain=(p['spin_keep']>.5)&(enable>.999)&(wz>.024)&((vx.abs()+vy.abs())<.001)
            valid,stored_state=self.read_turn(prev[:,:12])
            retained=torch.where(valid&ready,stored_state,torch.zeros_like(state))
            state=torch.where(retain,retained,state)
            lateral_grade=cross-p['grade_center']
            lateral_grade=lateral_grade.sign()*(lateral_grade.abs()-p['grade_band']).clamp_min(0.)
            along_grade=slope*grade_gate
            grade_spin=feedback.float()*ready.float()*(1.-share)
            # During a turn the two projections of the slope change
            # continuously. Offset the measured rolling and stepping
            # errors separately, leaving level motion unmodified.
            side_correction=(p['grade_turn_x']*along_grade+p['grade_turn_y']*lateral_grade).clamp(-.013,.013)
            forward_correction=(p['grade_vx']*along_grade+p['grade_vy']*lateral_grade).clamp(-.012,.012)
            error=(vy-odom+p['spin_trim']+grade_spin*side_correction).clamp(-.14,.14)
            maximum=p['spin_maximum']
            error=torch.where(retain,torch.maximum(-maximum,torch.minimum(maximum,error)),error)
            change=.02*p['spin_drift']*error/p['spin_range']
            lateral_i=((1.-p['spin_decay'])*state+change).clamp(-1.,1.)*ready.float()
            drift=enable*lateral_i
            vy_cmd=vy_cmd+p['drift_stroke']*p['spin_range']*drift
            cross_gain=p['grade_cross']*(1.+entry*(p['grade_late']-1.))
            vy_cmd=vy_cmd+feedback.float()*(cross_gain*lateral_grade).clamp(-.024,.024)
            # Gravity can bias the stance even when the wheel velocities
            # track their targets. Keep the geometry and normal-load
            # corrections separate from the lateral stroke command.
            ground=feedback.float()*entry
            balance=p['bank_shift']*lateral_grade+p['bank_roll']*along_grade
            p['bias']=p['bias']+ground*balance.clamp(-.035,.035)
            p['load']=p['load']+ground*(p['bank_force']*lateral_grade).clamp(-.13,.13)
            p['lead']=p['lead']+ground*(p['bank_dwell']*lateral_grade).clamp(-.012,.012)
            p['pitch']=p['pitch']+ground*(p['bank_front']*along_grade).clamp(-.021,.021)
            lift_change=p['bank_lift']*(lateral_grade.abs()+along_grade.abs())
            p['lift']=p['lift']+ground*lift_change.clamp(-.0014,.0026)
            vy_cmd=vy_cmd+ground*(p['bank_push']*along_grade).clamp(-.016,.016)
            # Load and clearance affect lateral traction. A longer
            # stroke alone can leave a wheel pinned during a turn.
            p['load']=p['load']+p['drift_support']*drift
            p['lift']=p['lift']+p['drift_clearance']*drift
            p['hip']=p['hip']+p['drift_width']*drift
            p['lead']=p['lead']+p['drift_contact']*drift
            p['pitch']=p['pitch']+p['drift_pitch']*drift
            wz_cmd=wz+boost*(1.-translate)
            wz_cmd=wz_cmd+p['yaw_pre']*(1.-entry)*wz
            # Start the turn while the stance is still changing. Direct
            # feedback remains local to the transition and vanishes in
            # rolling and lateral-only trials.
            launch=(1.-smooth(progress/p['entry_span']))*step*(1.-share)
            turn_request=(wz/.05).clamp(-1.,1.)
            # During the first fraction of a second the support stance
            # still resists yaw. Limit an opposing abduction moment and
            # ease the steering demand in before the first transfer.
            elapsed=progress*duration
            push=step*(1.-share)*(1.-smooth((elapsed/p['takeoff_duration']-.48)/.52))
            kick=push*turn_request
            p['w_gain']=p['w_gain']+p['entry_stroke']*launch
            # Track the first turn separately while the hips are moving.
            # The symmetric envelope peaks between the wide and compact
            # stances. All of these terms vanish before normal feedback.
            acquire=(1.-entry)*step*(1.-share)
            transferring=4.*entry*acquire
            effort=support_fraction(obs,prev,self.scale,F,p['transfer_start'],p['transfer_width'])
            # Both the request and the transfer window multiply these
            # changes below. They vanish in straight rolling and at cruise.
            p['acquire_bias']=(p['acquire_bias']+effort*p['transfer_bias']).clamp(-.012,.012)
            p['acquire_spin']=(p['acquire_spin']+effort*p['transfer_spin']).clamp(-.085,.14)
            p['acquire_steer']=(p['acquire_steer']+effort*p['transfer_steer']).clamp(-.32,.42)
            turn_error=(wz-omega).clamp(-.105,.105)
            # Keep the second steering correction local to the first
            # change of support. When the measured rate falls below the
            # command, supplement the differential wheel request.
            active_turn=(vx.abs()+vy.abs()<.001).float()*step
            active_turn=active_turn*smooth((wz-.024)/.016)*smooth((.087-wz)/.026)
            active_turn=active_turn*(1.-smooth((r.abs()+pitch.abs()-.071)/.066))
            low_force=1.-support_fraction(obs,prev,self.scale,F,p['pivot_load']-.83,
                                         p['pivot_load']*0.+1.68)
            active_turn=active_turn*smooth((1.-progress)/.061)
            active_turn=active_turn*(1.-p['pivot_guard']*(1.-low_force))
            window=smooth((elapsed-p['pivot_on'])/p['pivot_width'])
            window=window*smooth((p['pivot_off']-elapsed)/p['pivot_width'])
            pulse=active_turn*window
            deficit=smooth((wz-omega+.008)/.097)
            share_turn=p['pivot_hint']+(1.-p['pivot_hint'])*deficit
            pivot_weight=pulse*share_turn
            initial_turn=active_turn*push*deficit
            measured=(F*(obs[:,9:21:3]+self.zero[:,:12:3])).mean(1,True)
            direct=pivot_weight*p['pivot_twist']+pulse*(p['pivot_brake']*turn_error-p['pivot_angle']*measured)
            direct=direct+initial_turn*p['pivot_rise']
            pivot_angle=direct.clamp(-.013,.013)
            pivot_rate=(pivot_weight*p['pivot_steer']+initial_turn*p['pivot_push']).clamp(-.42,.53)


            # Wheel modes already carry the entry clock. The two least
            # significant bits in each rounded leg command share a single
            # 16-bit heading error and a distinct type marker. No additional
            # observations are required and the command can be interrupted.
            arc_record=feedback&(p['arc_enable']>.5)&(progress<.9999)
            arc_record=arc_record&((vx.abs()+vy.abs())<.001)&(wz>.026)&(wz<.082)
            arc_record=arc_record&(obs[:,5:6]<-.95)&((r.square()+pitch.square())<.015)
            arc_known,arc_old=self.read_turn(prev[:,:12],self.arc_pattern)
            arc_limit=p['arc_cap']
            arc_observed=torch.maximum(-arc_limit,torch.minimum(arc_limit,yaw_world))
            arc_change=(1.-p['arc_leak'])*(.085*arc_old)+.02*(wz-arc_observed)
            arc_lag=torch.where(arc_record&active&arc_known,arc_change.clamp(-.085,.085),torch.zeros_like(wz))
            # Do not keep pushing through an overshoot. Fade out before
            # retaining the ordinary lateral odometry at steady speed.
            arc_ramp=smooth((elapsed-p['arc_on'])/p['arc_width'])
            arc_stop=torch.minimum(duration,p['arc_end'])
            arc_ramp=arc_ramp*smooth((arc_stop-elapsed)/p['arc_off'])
            arc_debt=smooth((arc_lag-p['arc_dead'])/p['arc_band'])
            arc_lead=smooth((-arc_lag-.002)/p['arc_band'])
            arc_live=smooth((wz-yaw_world+.031)/.13)
            arc_weight=arc_record.float()*arc_ramp*(1.-p['arc_air']*effort)
            arc_weight=arc_weight*smooth((wz-.026)/.017)*smooth((.082-wz)/.021)
            arc_weight=arc_weight*(1.-smooth((r.abs()+pitch.abs()-.062)/.069))
            arc_push=arc_debt*(1.-p['arc_hold']*(1.-arc_live))
            arc_value=arc_weight*(arc_push-p['arc_brake']*arc_lead)
            arc_tilt=(arc_value*p['arc_stance']+arc_weight*p['arc_leg']*turn_error).clamp(-.009,.009)
            arc_value=arc_value*(1.-p['arc_slip']*smooth((yaw_world.abs()-.085)/.15))
            pivot_angle=(pivot_angle+arc_tilt).clamp(-.013,.013)
            pivot_rate=(pivot_rate+arc_value*p['arc_drive']).clamp(-.42,.53)
            wz_cmd=wz_cmd+arc_value*p['arc_rate']
            p['flex_fl']=p['flex_fl']+arc_value*p['arc_front']
            p['flex_hr']=p['flex_hr']+arc_value*p['arc_rear']
            p['bias']=p['bias']+arc_value*p['arc_roll']
            wz_cmd=wz_cmd+acquire*p['acquire_rate']*turn_error+transferring*p['acquire_spin']*turn_request
            fade=(p['spin_fade']+effort*p['transfer_fade']).clamp(-.8,2.6)
            drive=(p['spin_drive']+effort*p['transfer_drive']).clamp(-1.2,4.2)
            rate_correction,torso,assist_drive=turn_transfer(
                elapsed,acquire,turn_error,p['spin_fade_at'],fade,p['spin_torso'],drive)
            hip_damp,wheel_damp=transfer_damping(
                transferring,wz-omega,p['transfer_band'],p['transfer_hip'],p['transfer_wheel'])
            torso=torso+hip_damp
            assist_drive=assist_drive+wheel_damp
            wz_cmd=wz_cmd+rate_correction
            vy_cmd=vy_cmd+acquire*p['acquire_lat']*turn_request
            # A persistent heading error can occur when the front and
            # hind pairs carry different loads. Use only onboard signals.
            yaw_trim=(p['side_rate']*(wz-omega)+p['side_bend']*bend+
                      p['side_roll']*(obs[:,4:5]-p['side_level']))
            yaw_trim=yaw_trim.clamp(-p['side_limit'],p['side_limit'])
            wz_cmd=wz_cmd+ready.float()*share*step*yaw_trim
            # A turn can remain slower than requested under load. Increase
            # the stroke in proportion to sustained yaw-rate error only
            # after the original steering integrator has built up. Keep
            # its existing limits, use the previous SDK action as-is, and
            # taper the extra request as tilt or translation increases.
            pure=smooth(1.-(vx.abs()+vy.abs())/.04)*smooth((.095-r.abs()-pitch.abs())/.042)
            reserve=(lag-p['steering_threshold']).clamp(0.,.65)
            reserve=reserve*enable*ready.float()*smooth((wz-.018)/.017)*pure
            wz_cmd=wz_cmd+wz*(p['steering_reserve']*reserve).clamp_max(.75)
            vy_cmd=vy_cmd+p['steering_side']*reserve
            # The gait phase is integrated using actual stride rate.
            # Retain the original entry and high-error stroke.
            coast_progress=smooth((progress-p['coast_onset'])/(1.-p['coast_onset']))
            coast=step*enable*pure*coast_progress*smooth((wz-.018)/.017)
            coast=coast*(1.-p['coast_return']*smooth((lag-p['coast_threshold'])/.31))
            p['freq']=p['freq']+coast*torch.maximum((.61-p['freq']).clamp_max(0.),torch.minimum((2.85-p['freq']).clamp_min(0.),p['coast_rate']))
            p['lift']=p['lift']+coast*torch.maximum((.0006-p['lift']).clamp_max(0.),torch.minimum((.016-p['lift']).clamp_min(0.),p['coast_lift']))
            p['swing']=p['swing']+coast*torch.maximum((.24-p['swing']).clamp_max(0.),torch.minimum((.57-p['swing']).clamp_min(0.),p['coast_swing']))
            p['round_step']=p['round_step']+coast*torch.maximum((0.-p['round_step']).clamp_max(0.),torch.minimum((1.-p['round_step']).clamp_min(0.),p['coast_wave']))
            p['round_load']=p['round_load']+coast*torch.maximum((0.-p['round_load']).clamp_max(0.),torch.minimum((1.-p['round_load']).clamp_min(0.),p['coast_force']))
            p['round_lift']=p['round_lift']+coast*torch.maximum((0.-p['round_lift']).clamp_max(0.),torch.minimum((1.-p['round_lift']).clamp_min(0.),p['coast_height']))
            p['w_gain']=p['w_gain']+coast*p['coast_stroke']
            p['lead']=p['lead']+coast*p['coast_lead']
            p['lowpass_knee']=p['lowpass_knee']+coast*torch.maximum((0.-p['lowpass_knee']).clamp_max(0.),torch.minimum((.8-p['lowpass_knee']).clamp_min(0.),p['coast_filter']))
            # Additional lateral stroke only when the lateral error
            # accumulator is far from zero. The yaw-integrator term
            # optionally scales it down under high rotational demand.
            threshold=p['recenter_gate']
            excess=(lateral_i.abs()-threshold).clamp(0.,.42)
            excess=excess*smooth(excess/.105)*lateral_i.sign()
            pulse=excess*pure*enable*ready.float()*smooth((wz-.018)/.017)
            pulse=pulse*(1.-p['recenter_link']*smooth((lag-.44)/.30))
            vy_cmd=vy_cmd+(p['recenter_gain']*pulse).clamp(-.014,.014)
            p['load']=p['load']+p['recenter_hip']*pulse
            bound=p['side_turn_limit']
            wz_cmd=wz_cmd+blend*(1.-p['side_speed'])*(p['side_stroke']*memory).clamp(-bound,bound)
            excess=(wz_cmd-wz-p['side_angle']).clamp_min(0.)
            wz_cmd=wz_cmd-share*feedback.float()*p['side_integral']*excess
            # Roll is a component of projected gravity in body coordinates.
            # Smooth it across complete support exchanges. Do not re-enter
            # with stale state from a turn, slow roll, or a factory action.
            trimming=((p['trim_roll']>.5)&feedback&(vy>.024)&
                      ((vx.abs()+wz.abs())<.001)&(progress>=.9999))
            recognized,previous_tilt=self.read_turn(prev[:,:12],self.trim_pattern)
            state=torch.where(ready&recognized,previous_tilt,torch.zeros_like(r))
            drift=((-r-p['trim_center'])/.028).clamp(-1.,1.)
            update=state+p['trim_gain']*(drift-state)
            avg=update*.028
            gap=p['trim_gap']
            amount=(avg.abs()-gap).clamp_min(0.)
            level=(amount/p['trim_span']).clamp(0.,1.)*avg.sign()
            level=level.clamp_min(-1.)+p['trim_limit']*(-level).clamp_min(0.)
            headroom=1.-smooth((r.abs()+.44*pitch.abs()-.053)/.042)
            adjust=trimming.float()*level*headroom
            p['bias']=p['bias']+adjust*p['trim_hip']
            p['hip']=p['hip']+adjust*p['trim_width']
            p['load']=p['load']+adjust*p['trim_load']
            p['sag']=p['sag']+adjust*p['trim_sag']
            p['lift']=p['lift']+adjust*p['trim_lift']
            p['round_load']=p['round_load']+adjust*p['trim_round']
            p['swing']=p['swing']+adjust*p['trim_hold']
            p['freq']=p['freq']+adjust*p['trim_push']
            trim_state=update
            # Anticipate loss of travel as the second support pair is
            # brought in. Form a smooth interpolation across the first
            # two transfers and release it before the entry clock ends.
            start=smooth((vy-.028)/.016)*smooth((.075-vy)/.016)
            start=start*smooth((.003-vx.abs()-wz.abs())/.003)*lateral_heading.float()
            start=start*smooth((.02-r.square()-pitch.square())/.015)
            start=start*smooth((progress+.012)/(p['depart_arm']+.025))
            start=start*smooth((p['depart_fade']-progress)/.16)

            # Encode deficit only in the finite opening interval. The
            # preceding 20 ms of input cannot be attributed to this command
            # if there is no recognizable history. Reset on an interruption.
            eligible=lateral_heading&(progress<.9999)&(p['depart_i_entry']>.5)
            eligible=eligible&((vx.abs()+wz.abs())<.003)&(vy>.028)&(vy<.075)
            eligible=eligible&(obs[:,5:6]<-.95)&(r.square()+pitch.square()<.02)
            has_entry,prior_entry=self.read_turn(prev[:,:12],self.opening_pattern)
            known=has_entry&active&eligible
            old_gap=.08*prior_entry
            vlim=p['depart_i_gamma']
            measured=torch.maximum(-vlim,torch.minimum(vlim,odom))
            update=(1.-p['depart_i_decay'])*old_gap+.02*(vy-p['depart_i_scale']*measured)
            deficit=torch.where(known,update.clamp(-.08,.08),torch.zeros_like(vy))
            ext=-F*(80.*(old[:,2:12:3]-obs[:,11:21:3]-self.zero[:,2:12:3])
                    -40.*obs[:,27:37:3])
            # The loading cue is deliberately weak and bounded. Its only
            # role is to prioritize assistance when little travel is seen.
            load=((ext.clamp(0.,9.)-.1).mean(1,True)-2.2).clamp(-.7,.7)
            score=deficit+(p['depart_i_load']*load+p['depart_i_roll']*r).clamp(-.009,.009)
            help_level=smooth((score-p['depart_i_gap'])/p['depart_i_band'])
            help_level=help_level*smooth((progress-.03)/p['depart_i_early'].clamp_min(.04))
            gated=p['depart_i_base']+(1.-p['depart_i_base'])*help_level
            start=start*torch.where(p['depart_i_entry']>.5,eligible.float()*gated,torch.ones_like(start))
            p['extend']=p['extend']+p['depart_i_contact']*start
            p['adapt']=p['adapt']+p['depart_i_flex']*start
            half=smooth((progress-.07)/.4)
            close=smooth((progress-.49)/.38)
            gain=(1.-half)*p['depart_early']+(half-close)*p['depart_middle']+close*p['depart_end']
            effort=80.*(old[:,:12:3]-obs[:,9:21:3]-self.zero[:,:12:3])-35.*obs[:,25:37:3]
            reserve=(effort.abs().amax(1,True)-p['depart_threshold']).clamp(0.,4.)*.25
            depleted=smooth((vy-odom-.006)/.064)
            amount=vy*(gain+p['depart_slip']*depleted)+p['depart_odometry']*(vy-odom).clamp(-.061,.061)
            amount=amount+p['depart_roll']*r-p['depart_damp']*wx.clamp(-.38,.38)*.081
            cap=p['depart_bound']
            amount=start*torch.maximum(-cap,torch.minimum(cap,amount))
            vy_cmd=vy_cmd+amount*(1.-p['depart_relief']*reserve)
            p['freq']=p['freq']+start*p['depart_rate']
            p['lift']=p['lift']+start*p['depart_lift']
            p['hip']=p['hip']+start*p['depart_stance']
            p['offset']=p['offset']+start*p['depart_share']
            wz_cmd=wz_cmd+start*(p['depart_trim']-p['depart_spin']*omega.clamp(-.098,.098))

        else:
            radius=torch.minimum(torch.where(active,rad,rad*0.)+.02/p['rise'],step)
            gait=smooth((radius-.2)/.8)
            vy_cmd,wz_cmd=vy,wz
        ang=p['freq']*(2*math.pi*.02)
        ct,st=ang.cos(),ang.sin()
        new_c=c*ct-s*st
        new_s=s*ct+c*st
        if self.adaptive:
            c2=new_c*new_c-new_s*new_s
            s2=2.*new_c*new_s
            harmonics=torch.cat([new_c,new_s,c2,s2,c2*new_c-s2*new_s,s2*new_c+c2*new_s],1)
            coeff=parameters[:,len(PRE_SHAPE):len(PRE_SHAPE)+len(MODES)*len(WAVES)].reshape(-1,len(MODES),len(WAVES))
            forcing=(coeff*harmonics[:,None,:]).sum(2)
            mag=((vy.abs()+wz.abs())/.05).clamp(0.,1.12)
            correction=forcing*(step*gait*mag*(.12+.88*entry))
            sway_wave,twist_wave,k_roll,k_pitch,k_diag,balance_wave,drive_wave,steer_wave=correction.split(1,1)
        phase=torch.where(new_s>=0.,1.,-1.)*torch.acos(new_c.clamp(-1.,1.))/(2*math.pi)
        d=phase+.25*(1.-D)+p['shift']*S
        if self.adaptive:
            d=d+p['shift_f']*F
        # One sample either side of the center gives the local velocity and
        # acceleration via symmetric differences at the 50 Hz sample period.
        t=d.unsqueeze(1)+self.look*p['freq'].unsqueeze(1)
        t=t-torch.floor(t+.5)
        u=(t/p['swing'].unsqueeze(1)+.5).clamp(0.,1.)
        wave=t+.5-smoother(u)
        hcurve=4.*u*(1.-u)
        bell=hcurve.square()*(1.+p['shape'].unsqueeze(1)*(hcurve-1.))
        if self.adaptive:
            # A sinusoidal stroke trades some flat contact time for smaller
            # velocity and acceleration discontinuities during swing.
            arg=t*(2.*math.pi)
            wave=wave+p['round_step'].unsqueeze(1)*(-.26*arg.sin()-wave)
            bell=bell+p['round_lift'].unsqueeze(1)*((.5+.5*arg.cos()).square()-bell)
        load_phase=d+p['lead']*p['freq']
        if self.adaptive:
            cush_change=step*enable*pure*smooth((wz-.018)/.017)*smooth((progress-.81)/.19)
            load_phase=load_phase+p['cushion_shift']*cush_change
        load_phase=load_phase-torch.floor(load_phase+.5)
        support=.5+gait*(smoother((load_phase.abs()-.25)/p['width']+.5)-.5)
        if self.adaptive:
            support=support+p['round_load']*(.5-.5*gait*(load_phase*(2.*math.pi)).cos()-support)
            # Avoid forcing loaded wheels to slide inwards. Allow extra
            # closure in swing and vary vertical support during transfer.
            opening=(1.-entry)*step
            middle=4.*entry*opening
            portion=(p['plant_share']+D*p['plant_pair']).clamp(0.,.70)
            support=support+opening*portion*(.5-support)
            level=1.-smooth((r.abs()+.5*pitch.abs()-.022)/.022)
            overlap=entry*p['overlap']+(1.-entry)*p['overlap_start']
            overlap=step*level*(overlap+D*p['overlap_diagonal']).clamp(0.,.58)
            support=support+overlap*(.5-support)
            # The two diagonals exchange load twice per gait cycle. Keep
            # their nominal total unchanged while varying the duration at
            # nearly even support and the maximum of the load envelope.
            fraction=2.*support-1.
            balanced=fraction*(1.-fraction.square())
            adjust=p['support_round']+p['support_pulse']*fraction.square()
            support=(support-.5*entry*balanced*adjust).clamp(0.,1.)
            swing_close=gait*(1.-support)*(opening*p['intro_close']+middle*p['intro_center'])
            p['lift']=p['lift']+opening*p['intro_lift']
            p['lift']=p['lift']+overlap*p['overlap_height']
            p['extend']=p['extend']+opening*p['intro_extend']
            p['sag']=p['sag']+opening*p['intro_sag']
            p['adapt']=p['adapt']+opening*p['intro_follow']
            p['lowpass_knee']=(p['lowpass_knee']+opening*p['intro_soft']).clamp(0.,.72)
        # A stance leg rolls freely in x and moves against lateral body
        # motion. Front/hind lateral velocities oppose each other for yaw.
        v_lat=(p['y_gain']*vy_cmd+p['skew']*wz_cmd*.2277)+F*(p['w_gain']*wz_cmd*.2277+p['offset']*vy_cmd)
        delta=wave*(gait*v_lat/(p['height']*p['freq'])).unsqueeze(1)
        a0=(p['hip']-S*p['bias'])
        if self.adaptive:
            a0=a0+step*entry*torch.cat([p[k] for k in CAMBER],1)
        a=(a0.unsqueeze(1)+S.unsqueeze(1)*delta).clamp(.002,.365)
        if self.adaptive:
            a=(a+swing_close.unsqueeze(1)).clamp(.002,.365)
        h=p['height'].unsqueeze(1)-bell*(p['lift']*gait).unsqueeze(1)
        if self.adaptive:
            h=h-bell*(lift_front*.5*(1.+F)).unsqueeze(1)
            h=h+p['extend'].unsqueeze(1)*(support-.5).unsqueeze(1)
            # The body rises and falls as the load is transferred. Vary
            # the common leg height smoothly across each double-support
            # interval, using centered derivatives for the inverse model.
            arg=2.*(phase.unsqueeze(1)+self.look*p['freq'].unsqueeze(1))*(2.*math.pi)
            correction=p['height_c'].unsqueeze(1)*arg.cos()+p['height_s'].unsqueeze(1)*arg.sin()
            correction=correction+p['height_4c'].unsqueeze(1)*(2.*arg).cos()
            correction=correction+p['height_4s'].unsqueeze(1)*(2.*arg).sin()
            h=h+correction*(step*(entry+(1.-entry)*p['height_tau'])).unsqueeze(1)
        # Two 0.18 m links, 0.081 m wheel and 18.5 mm half-width.
        projected=((h-.142291*a.sin())/a.cos()-.081)/.36
        z0=((p['height']-.142291*a0.sin())/a0.cos()-.081)/.36
        mid0=p['pitch']
        k0=2.*torch.acos((z0/mid0.cos()).clamp(.81,.996))
        k=2.*torch.acos((projected/mid0.cos().unsqueeze(1)).clamp(.81,.996))
        mid=mid0.unsqueeze(1)+p['move'].unsqueeze(1)*(k-k0.unsqueeze(1))
        k=2.*torch.acos((projected/mid.cos()).clamp(.81,.996))
        # Body balance through load transfer. Forces are clipped to avoid
        # extrapolating beyond the sampled contact range of the learned prior.
        load=(18.987425*9.81*.5)*support*(1.+S*p['load'])
        if self.adaptive:
            load=load+(18.987425*9.81*.5)*(1.-entry)*step*support*(p['entry_diag']*D+p['entry_load']*S)
        load=load+F*(p['pitch_f']*pitch+p['pitch_v']*wy)-S*(p['roll_f']*r+p['roll_v']*wx)
        load=load.clamp(0.,118.)
        aq=torch.stack((a,k,mid),dim=-1)
        q=aq[:,1]
        dq=(aq[:,2]-aq[:,0])*25.
        ddq=(aq[:,2]+aq[:,0]-2.*q)*2500.
        features=torch.cat([q,load.unsqueeze(2),dq,ddq*p['d_acc'].unsqueeze(2)],dim=2)
        tau=self.inverse(features.clamp(-1000.,1000.))
        local=q+(.025*p['d_vel'].unsqueeze(2))*dq
        a1,k1,mid1=local.unbind(-1)
        aim=torch.stack([a1,mid1-.5*k1,k1],dim=-1)+tau*(p['sag']/80.).unsqueeze(2)
        abd=S*aim[:,:,0]-p['roll_k']*r-p['roll_d']*wx
        yaw_error=(wz-omega+p['yaw_servo']*(wz_cmd-wz)).clamp(-.65,.65)
        abd=abd+F*p['yaw_d']*yaw_error
        if self.adaptive:
            meas=obs[:,9:21]+self.zero[:,:12]
            pos=meas[:,::3]
            abd=abd+p['adapt']*(pos-S*a[:,1])*support
            # A positive S * hip angle points inwards on both sides.
            # Open both pairs and allow extra travel during swing. A
            # bounded common correction responds to excessive body roll.
            free=1.-support*(1.-p['abduct_support'])
            abd=abd-S*open_hips*free-p['abduct_trim']*r.sign()*roll_excess.clamp_max(.04)*walking_side
            abd=abd+F*p['entry_twist']*launch*turn_request
            abd=abd+kick*(p['takeoff_y']+F*p['takeoff_bias'])
            abd=abd+F*transferring*turn_request*p['acquire_bias']
            abd=abd+S*p['contact']*(k[:,1]-meas[:,2::3]*F)*.10*step
            # At a slow roll a width change can take several seconds under
            # lateral friction. Feedback on a pair's mean camber compensates
            # this lag without reacting to a common side-shift or to yaw.
            front_camber=.5*(pos[:,0:1]-pos[:,1:2])
            rear_camber=.5*(pos[:,2:3]-pos[:,3:4])
            narrow=smooth((.081-front_camber-rear_camber)/.029)*(1.-step)
            front_err=p['camber_gain_f']*(p['camber_front']-front_camber)
            rear_err=p['camber_gain_r']*(p['camber_rear']-rear_camber)
            correction=torch.where(F>0.,front_err,rear_err).clamp(-.012,.012)
            abd=abd+S*(1.-step)*correction
            common=(pos+p['bias']).mean(1,True)
            measured_twist=(pos*F).mean(1,True)
            abd=abd+(1.-step)*(p['hold_lateral']*common+F*p['hold_turn']*measured_twist).clamp(-.065,.065)
            # Trim the static hip errors at the end of a rolling stop.
            # Fade the adjustment for motion and for a stepping posture.
            quiet=(1.-step)*(1.-smooth(vx.abs()/.025))*smooth((.061-spread)/.036)
            rest=torch.cat([p['rest_'+leg] for leg in ('fl','fr','hl','hr')],1)
            abd=abd+quiet*S*rest/80.
            # The previous left/right differential can store a decaying
            # heading correction during braking. A stepping pair has to
            # finish its last stance before that memory is valid.
            stopping=(p['brake_i']>0.)&(vx.abs()+activity<.002)
            previous_turn=torch.where(rad<.001,(wheels*S).mean(1,True),torch.zeros_like(rad))
            stop_turn=((1.-p['brake_leak'])*previous_turn-p['brake_i']*omega).clamp(-.78,.78)
            abd=abd+F*torch.where(stopping,p['brake_twist']*stop_turn,torch.zeros_like(rad))
            flex=aim[:,:,2]+p['k_bias']*(support-.5)
            abd=abd+sway_wave+F*twist_wave+S*balance_wave
            flex=flex+S*k_roll+F*k_pitch+D*k_diag
            # Share the initial effort between the two diagonals. Hip-pitch
            # compensation keeps the nominal shank/thigh midpoint angle.
            bias_fl=opening*p['intro_fl']+middle*p['intro_fl_mid']
            bias_hr=opening*p['intro_hr']+middle*p['intro_hr_mid']
            bias_x=.25*((1.+F)*(1.+S)*bias_fl-(1.-F)*(1.-S)*bias_hr)
            bias_hl=opening*p['plant_hl']+middle*p['plant_hl_mid']
            bias_fr=opening*p['plant_fr']+middle*p['plant_fr_mid']
            bias_x=bias_x+.25*((1.-F)*(1.+S)*bias_hl-(1.+F)*(1.-S)*bias_fr)
            abd=abd+bias_x/80.
            pair=opening*p['intro_pair']+middle*p['intro_pair_mid']
            flexion=opening*p['intro_knee']+middle*p['intro_knee_mid']
            change=D*pair+(.5+.5*D)*flexion
            change=change+(.5-.5*D)*opening*((1.-support)*p['plant_swing']+support*p['plant_support'])
            # Independently bias roll and pitch of the supporting body.
            # Flexion is mirrored in the hind legs by F below.
            change=change+opening*(S*p['onset_fold']+F*p['onset_thigh'])
            abd=abd+opening*(F*p['onset_twist']-p['onset_lean']*r-p['onset_tilt']*wx*.08)
            abd=abd+opening*support*p['onset_unload']*(pos-old[:,:12:3])
            flex=flex+change
            aim_pitch=aim[:,:,1]-.5*change
        else:
            flex=aim[:,:,2]
            aim_pitch=aim[:,:,1]
        q_ref=torch.stack([abd,F*aim_pitch,F*flex],dim=-1).reshape(-1,12)
        if self.adaptive:
            q_ref=q_ref+torch.cat([p[k] for k in TRIMS],dim=1)/80.
            lift_bias=torch.cat([p['narrow_'+leg] for leg in ('fl','fr','hl','hr')],1)
            pitch_bias=p['narrow_pitch']*(1.+F)*(1.-S)*.25
            knee_bias=F*(p['narrow_roll']*S+p['narrow_diag']*D)
            pose_adjust=torch.stack([lift_bias,pitch_bias,knee_bias],dim=-1).reshape(-1,12)
            q_ref=q_ref+(narrow/80.)*pose_adjust
            progress_front=smooth((front_camber-.047)/.009)
            glide_early=(1.-progress_front)*(1.-step)*smooth(vx/.036)
            glide_mid=glide_early*progress_front*4.
            trim_early=torch.cat([p[k] for k in ROLL_TRIMS[:12]],1)
            trim_mid=torch.cat([p[k] for k in ROLL_TRIMS[12:]],1)
            q_ref=q_ref+(glide_early*trim_early+glide_mid*trim_mid)/80.
        # Filter the actual leg command and bound every change, including
        # the first sample after a switch from the factory policy.
        q_prev=old[:,:12]
        diff=q_ref-q_prev
        rate=p['rate']
        ratecap=p['ratecap'] if self.adaptive else .043
        q_des=q_prev+rate*diff/torch.maximum(torch.ones_like(rate),diff.abs().amax(1,True)*rate/ratecap)
        if self.adaptive:
            # Bound the position-error component of PD control. Damping
            # and impacts are still measured from the full dynamics.
            # Filter sagittal targets separately from the lateral stroke.
            # Retain the SDK gains, soften the requested position change.
            qx,qy,qk=q_des[:,::3],q_des[:,1::3],q_des[:,2::3]
            slow=p['lowpass_knee']*step
            # Allow the front legs to follow a gentler pitch and flexion
            # trajectory on lateral steps. Taper the extra delay between
            # support and swing, separately from the opening steps.
            sway=step*share*(1.+F)*.25*((1.-S)+p['front_symmetry']*(1.+S))
            stance_mix=p['front_delay']*ready.float()+p['front_transfer']*(~ready).float()
            delay=stance_mix+p['front_swing']*(1.-support)
            pitch_lag=(slow+sway*(delay+p['front_lead'])).clamp(0.,.76)
            knee_lag=(slow+sway*(delay+p['front_hold']*support)).clamp(0.,.76)
            qy=qy+pitch_lag*(q_prev[:,1::3]-qy)
            qk=qk+knee_lag*(q_prev[:,2::3]-qk)
            vel_y=obs[:,26:37:3]*20.
            torque=80.*(qy-meas[:,1::3])-2.*vel_y
            bound=p['soft_limit']
            fr=(1.+F)*(1.-S)*.25
            qy=qy+fr*p['soft_pitch']*step*(torque.clamp(-bound,bound)-torque)/80.
            # Bound the flexion component of the position command. The
            # damping term remains intact. Leave stance extension unchanged.
            lift=(F*(qk-meas[:,2::3])-p['lift_effort']/80.).clamp_min(0.)
            softness=p['lift_soft']+(1.-p['lift_soft'])*fr*p['lift_front']
            qk=qk-F*step*softness*lift
            # A wheel that remains loaded through the middle of swing can
            # steer the robot about that corner. Estimate knee effort from
            # the preceding setpoint, position and measured velocity. Apply
            # flexion to the loaded leg only, within a bounded phase window.
            prior_knee=80.*(q_prev[:,2::3]-meas[:,2::3])-40.*obs[:,27:37:3]
            stuck=(-F*prior_knee-p['release_floor']).clamp_min(0.)
            mid_swing=d-p['release_phase']-.02*p['freq']
            mid_swing=mid_swing-torch.floor(mid_swing+.5)
            window=smooth(1.65*(1.-mid_swing.abs()/p['release_width']))
            window=window*(1.-.5*(1.-S*vy.sign())*p['release_side'])
            relief=(p['release_force']*stuck/80.).clamp_min(0.)
            qk=qk+F*torch.minimum(p['release_limit'],relief)*window*entry*step*share
            # The left hind wheel can remain loaded for an entire turn.
            # Apply extra flexion in the swing window to permit lateral
            # movement of this support point. No steering or global gain
            # change is required. Other corners can share the response.
            hl=(1.-F)*(1.+S)*.25
            release=(p['spin_release']*stuck/80.+(p['spin_clearance']+center*p['spin_tuck'])*hl)
            corner=hl+(1.-hl)*p['spin_corners']
            qk=qk+F*torch.minimum(p['release_limit'],release)*window*entry*step*(1.-share)*corner
            # Relax only the extension effort at the right front knee.
            # The measured actuator peak is evaluated after integration.
            extension=80.*(meas[:,2::3]-qk)+40.*obs[:,27:37:3]
            relieve=(extension-p['fr_extend_max']).clamp(.0,3.)
            qk=qk+fr*step*p['fr_extend_soft']*relieve/80.
            # Change leg length at nearly constant mean link pitch. In
            # the symmetric sagittal model the moment conjugate to knee
            # flexion is tau_k - .5*tau_y, with an axial force arm of
            # .18*sin(k/2). This estimates compression, not a contact-force
            # bound. Wheel dynamics and lateral forces are unmodelled.
            old_ratio=p['axial_prior']
            kd=40.*p['axial_damping']
            m_y=80.*(qy+old_ratio*(q_prev[:,1::3]-qy)-meas[:,1::3])-kd*obs[:,26:37:3]
            m_k=80.*(qk+old_ratio*(q_prev[:,2::3]-qk)-meas[:,2::3])-kd*obs[:,27:37:3]
            arm=(.18*(.5*meas[:,2::3]).sin().abs()).clamp(.026,.095)
            excess=(-F*(m_k-.5*m_y)-arm*p['axial_peak']).clamp_min(0.)
            amount=torch.minimum(p['axial_limit'],excess*p['axial_yield'])
            amount=amount-p['axial_share']*amount.mean(1,True)
            change=F*step*entry*amount/(80.*(1.+.5*p['axial_pitch']))
            qk=qk+change
            qy=qy-p['axial_pitch']*change
            # With both diagonal pairs still close to the idle stance,
            # the large lateral setpoint change primarily loads the
            # front left and rear right hips. Relax only the inward
            # position component and gradually restore the normal range.
            # This is not a bound on total torque (damping and impacts).
            fl=(1.+F)*(1.+S)*.25
            hr=(1.-F)*(1.-S)*.25
            onset=p['entry_fade']
            softness=step*p['entry_soft']*(1.-smooth((progress-onset)/(1.-onset)))
            inward=80.*S*(qx-meas[:,::3])
            excess=fl*(inward-p['entry_fl']).clamp_min(0.)+hr*(inward-p['entry_hr']).clamp_min(0.)
            qx=qx-S*softness*excess/80.
            # Ease the position request when the initial hip effort is
            # high. The estimate includes a fraction of velocity damping.
            # Only reduce the requested deflection, never reverse it.
            error=80.*(qx-meas[:,::3])
            predicted=error-40.*obs[:,25:37:3]*p['plant_speed']
            above=(predicted*error.sign()-p['plant_upper']).clamp_min(0.)
            relief=p['plant_relax']+hl*(p['plant_relax_hl']-p['plant_relax'])
            release=p['plant_release']
            relief=relief*step*(1.-smooth((progress-release)/(1.-release)))
            qx=qx-error.sign()*torch.minimum(above,error.abs())*relief/80.
            # Share support while preserving the damping of the factory PD.
            # Yield only toward the measured position. Taper compliance
            # when the controlled body starts to tip or the stroke ends.
            margin=p['yield_tilt']
            taper=1.-smooth((r.abs()+.5*pitch.abs()-margin)/.046)
            transition=smooth((progress-p['yield_shift'])/(1.-p['yield_shift']))
            flexion=80.*(qx-meas[:,::3])
            est=flexion-40.*obs[:,25:37:3]*p['yield_damping']
            move=flexion*0.
            for key,part in (('fl',fl),('hr',hr),('hl',hl)):
                factor=(1.-transition)*p['yield_start_'+key]+transition*p['yield_'+key]
                threshold=(1.-transition)*p['yield_entry_'+key]+transition*p['yield_limit_'+key]
                threshold=threshold*(1.+p['yield_bias_'+key]*S*flexion.sign())
                excess=(est*flexion.sign()-threshold).clamp_min(0.)
                move=move+factor*part*torch.minimum(excess,flexion.abs())
            qx=qx-step*taper*flexion.sign()*torch.minimum(move,p['yield_range'])/80.
            # On the FL/HR support diagonal the estimated lateral hip
            # torques often oppose each other. Reduce simultaneous effort
            # and allow the other hip on the same axle to take a fraction.
            # Keep ordinary rolling, recovery and high tilt unaffected.
            tau=80.*(qx-pos)-40.*obs[:,25:37:3]*p['share_speed']
            coeff=fl*p['share_front']+hl*p['share_back']+hr*p['share_rear']
            fraction=coeff*(entry+p['share_start']*(1.-entry))
            fraction=fraction*(support+p['share_swing']*(1.-support))
            relief=fraction.clamp(0.,.94)*(tau.abs()-p['share_rest']).clamp_min(0.)
            cut=tau.sign()*torch.minimum(relief,p['share_limit'])
            rear=cut[:,3:4]
            opposing=torch.minimum((-tau[:,:1]*rear.sign()).clamp_min(0.),rear.abs())
            diagonal=rear.sign()*opposing*p['share_diagonal']
            shift=fl*diagonal+hl*(rear-diagonal)*p['share_near']
            shift=shift+fr*p['share_pair']*(cut[:,:1]+cut[:,2:3])
            amount=torch.maximum(-p['share_limit'],torch.minimum(p['share_limit'],shift-cut))
            qx=qx+step*taper*amount/80.
            # Estimate the front-to-rear contrast of lateral effort.
            # A shared shift of the two legs on one axle preserves
            # the commanded left-to-right difference on that axle.
            moment=(F*(80.*(qx-pos)-40.*obs[:,25:37:3]*p['takeoff_damp'])).mean(1,True)
            sign=turn_request.sign()
            floor=p['takeoff_min']+p['takeoff_gain']*(p['takeoff_target']*wz.abs()-sign*omega)
            relief=torch.minimum((floor-sign*moment).clamp_min(0.),p['takeoff_limit'])
            qx=qx+F*kick*p['takeoff_turn']*relief/80.
            qx=qx+F*torso
            # Counteract the small transient change in support. Leave
            # the leg increment and effort bounds in force.
            gain_x=.5*((1.+F)*p['course_front']+(1.-F)*p['course_rear'])
            lean=steer_i*(S*gain_x+F*p['course_twist'])/80.
            change_x=qx-lean-q_prev[:,::3]
            safe_x=q_prev[:,::3]+torch.maximum(-ratecap,torch.minimum(ratecap,change_x))
            qx=qx+course*(safe_x-qx)
            # Soften the most heavily driven parts of a slow step. At
            # small displacement prefer following the observed joint over
            # insisting on the full lateral force during support exchange.
            # Restore posture if either the body or a single leg deviates.
            balance_margin=1.-smooth((r.abs()+.65*pitch.abs()-p['flex_tilt'])/.039)
            departure=(pos-S*a[:,1]).abs()
            on_path=1.-smooth((departure-p['flex_angle'])/.047)
            transfer_weight=support+p['flex_air']*(1.-support)
            partial=entry+(1.-entry)*p['flex_early']
            stage=(1.-p['flex_approach'])+p['flex_approach']*smooth((progress-.48)/.49)
            allowed=step*balance_margin*stage*smooth((vy+wz-.021)/.017)
            allowed=allowed*smooth((.024-vx.abs())/.019)
            # obs velocity is joint rad/s times .05. Keep at least 17%
            # of the nominal damping and bound the offset independently.
            torque=80.*(qx-pos)-40.*obs[:,25:37:3]*p['flex_speed']
            channel=hr*p['flex_hr']+fl*p['flex_fl']+hl*p['flex_hl']
            floor=hr*p['flex_floor']+fl*p['flex_front']+hl*p['flex_left']
            floor=floor*(1.+S*torque.sign()*p['flex_bias'])
            excess=(torque.abs()-floor).clamp_min(0.)
            amount=excess*torque.sign()*(channel*transfer_weight*partial*on_path).clamp(0.,1.)
            redirect=hl*amount[:,3:4]*p['flex_across']+fr*amount[:,:1]*p['flex_pair']
            change=torch.maximum(-p['flex_span'],torch.minimum(p['flex_span'],redirect-amount))
            # Effective slew is never enlarged past the existing request
            # or the permitted nominal motion of one control step.
            before=qx-q_prev[:,::3]
            extent=torch.maximum(ratecap,before.abs())
            delta=before+allowed*change/80.
            qx=qx+(torch.maximum(-extent,torch.minimum(extent,delta))-before)
            # Only remove the inward component above the estimated limit.
            # Use part of the relief on the opposing hip if it is loaded.
            old_step=qx-q_prev[:,::3]
            axis_torque=80.*(qx-pos)-24.*obs[:,25:37:3]
            stress=(-axis_torque[:,3:4]-p['pivot_press']).clamp(0.,3.2)
            budget=(p['pivot_rear']*pivot_weight*stress).clamp_max(1.75)
            unload=hr*budget-fl*p['pivot_couple']*torch.minimum(budget,axis_torque[:,:1].clamp_min(0.))
            add=F*pivot_angle+unload/80.
            width=torch.maximum(ratecap,old_step.abs())
            delta=torch.maximum(-width,torch.minimum(width,old_step+add))
            qx=qx+(delta-old_step)

            error=80.*(qy-meas[:,1::3])
            width=p['entry_fr']
            qy=qy+fr*softness*(error.clamp(-width,width)-error)/80.
            # Moderate longitudinal motion of the two front axles as
            # knee targets move. A unit of wheel rotation corresponds to
            # less knee than hip travel in the nominal bent pose.
            travel=(qy-q_prev[:,1::3])+p['axle_couple']*(qk-q_prev[:,2::3])
            amplitude_y=p['axle_entry']+ready.float()*(p['axle_step']-p['axle_entry'])
            bias_y=amplitude_y*travel*(fr+fl*p['axle_pair'])
            limit_y=p['axle_limit']
            qy=qy-step*share*torch.maximum(-limit_y,torch.minimum(bias_y,limit_y))
            # Take up the residual drift of a standing start while the
            # common wheel target changes sign. At cruising speed the
            # envelope is zero. Do not apply it in a stepping gait.
            crossing=1.-smooth(-wheels.mean(1,True)/p['lead_span'])
            leading=crossing*(1.-step)*smooth((vx-.025)/.015)*(1.+F*p['lead_front'])
            qy=qy+leading*p['lead_thigh']
            qk=qk+leading*p['lead_knee']
            q_des=torch.stack([qx,qy,qk],dim=-1).reshape(-1,12)
            if self.turn_balance is not None:
                q_des=self.turn_balance(obs,q_des,meas,progress,parameters[:,BALANCE_START:BALANCE_END])
            cush_time=d-p['cushion_start']
            cush_time=cush_time-torch.floor(cush_time+.5)
            cush_alpha=p['cushion_wide']
            cush_width=p['cushion_span']
            cush_zone=cush_alpha+(1.-cush_alpha)*smooth(1.5*(1.-cush_time.abs()/cush_width))
            cush_gate=step*enable*pure*smooth((wz-.018)/.017)*smooth((progress-.81)/.19)
            cush_taper=1.-smooth((r.abs()+pitch.abs()*.65-.031)/.036)
            cush_mask=cush_zone*cush_gate*cush_taper*(1.+F*p['cushion_bias'])
            cush_stretch=p['cushion_release']*F
            cush_sag=p['cushion_mix']*cush_stretch
            cush_extra=torch.stack([p['cushion_hip']*cush_zone*0.,-cush_sag,cush_stretch],dim=-1)
            cush_damp=(q_prev-q_des)*p['cushion_filter']+p['cushion_damp']*obs[:,25:37]*.5
            cush_hip=p['cushion_hip']
            cush_one=1.+0.*cush_hip
            cush_blend=torch.cat([cush_hip,cush_one,cush_one],1)
            cush_corr=cush_extra+cush_damp.reshape(-1,4,3)*cush_blend.unsqueeze(1)
            q_des=q_des+(cush_mask.unsqueeze(2)*cush_corr).clamp(-.005,.005).reshape(-1,12)

            # When rolling, use the actual hip separation to avoid
            # widening too far against the weight on the hind wheels.
            vx_only=(vy.abs()+wz.abs()<.0006).float()*(1.-step)
            vx_only=vx_only*smooth((vx-.024)/.018)*smooth((.082-vx)/.023)
            compact=smooth((rear_camber-p['ease_open'])/p['ease_width'])
            compact=compact*(1.-smooth((r.abs()+pitch.abs()-p['ease_tilt'])/.035))
            roll_ease=compact*vx_only
            ease=torch.cat([p['ease_'+leg]for leg in ('fl','fr','hl','hr')],1)
            shift=roll_ease*(-S*ease/80.+p['ease_roll']*r)
            # Prior PD effort describes the joint which supported the
            # previous tick. Interpolate with the requested target for
            # the new stance and cap the final correction independently.
            to_step=(vx.abs()<.0007).float()*step
            to_step=to_step*smooth((wz+vy-.026)/.017)*smooth((.081-wz-vy)/.021)
            to_step=to_step*(1.-smooth((r.abs()+.64*pitch.abs()-.049)/.047))
            to_step=to_step*(p['compliance_early']+(1.-p['compliance_early'])*smooth((progress-.58)/.39))
            active=to_step*(p['compliance_hold']+(1.-p['compliance_hold'])*entry)
            query=q_des[:,::3]+p['compliance_mix']*(q_prev[:,::3]-q_des[:,::3])
            load_x=80.*(query-pos)-40.*p['compliance_speed']*obs[:,25:37:3]
            threshold=(hr*p['compliance_rear']+(fl+hl)*p['compliance_front'])
            threshold=threshold*(1.+S*load_x.sign()*p['compliance_bias'])
            over=(load_x.abs()-threshold).clamp_min(0.)*load_x.sign()
            level=p['compliance_air']+(1.-p['compliance_air'])*support
            lessen=(hr*p['compliance_hr']+fl*p['compliance_fl']+hl*p['compliance_left'])*level*over
            spread=p['compliance_cross']*(hl*lessen[:,3:4]+fr*lessen[:,:1])
            ease=torch.maximum(-p['compliance_clip'],torch.minimum(p['compliance_clip'],spread-lessen))
            shift=shift+active*ease/80.
            # Use measured joint velocities and the previous setpoint
            # so that the sagittal filter vanishes at rest. Reduce it
            # during compression, preserving stance support.
            load_level=1.-p['compliance_load']*support
            trim=torch.cat([p['compliance_side'],p['compliance_prior'],p['compliance_prior']],1)
            follow=(q_prev-q_des).reshape(-1,4,3)*trim.unsqueeze(1)
            advance=.4*obs[:,25:37].reshape(-1,4,3)*p['compliance_rate'].unsqueeze(1)
            corr=(active*load_level).unsqueeze(2)*(follow+advance)
            corr=corr+torch.stack([shift,shift*0.,shift*0.],2)
            scale=p['compliance_limit']
            extra=torch.maximum(-scale,torch.minimum(scale,corr.flatten(1)))
            before=q_des-q_prev
            ext=torch.maximum(ratecap,before.abs())
            target=torch.maximum(-ext,torch.minimum(ext,before+extra))
            q_des=q_des+(target-before)

            limit=p['cap']/80.
            q_des=meas+torch.maximum(-limit,torch.minimum(q_des-meas,limit))
            # Keep the effort limit and restrict the extra position
            # change even on transitions from an unrelated gait.
            requested=(self.pair_mode*(q_des-self.zero[:,:12])).sum(1,True)
            shift=(p['spin_ref']+p['spin_span']*lateral_i-requested).clamp(-.0024,.0024)
            pose_gain=torch.where(retain,p['spin_retain_pose'],torch.ones_like(shift))
            update=self.pair_mode*shift*enable*(progress>=.9999).float()*pose_gain
            along=(self.side_mode*(q_des-self.zero[:,:12])).sum(1,True)
            align=(p['side_roll_ref']+p['side_roll_span']*next_x-along).clamp(-.0024,.0024)
            update=update+self.side_mode*align*roll_active*(progress>=.9999).float()
            residual=q_des-meas
            update=torch.maximum((-limit-residual).clamp_max(0.),
                                 torch.minimum((limit-residual).clamp_min(0.),update))
            q_des=q_des+update
        # Common drive and left/right wheel speed difference. Modal rolling
        # velocities have zero sum and zero left/right difference.
        vx_target=vx*p['x_gain']+p['ff_x']*vy
        mean=(-vx_target+wz*p['com'])/.081
        side_radius=.0574+.142291*p['hip'].cos()-p['height']*p['hip'].sin()
        turn=(wz*p['w_wheel']+p['yaw_w']*yaw_error)*side_radius/.081
        mean_old=wheels.mean(1,True)
        turn_old=(wheels*S).mean(1,True)
        if self.adaptive:
            # The common correction is added after the ordinary wheel
            # slew limit. Do not carry it into that limit a second time:
            # this can otherwise accumulate a large mean wheel speed.
            mean_old=mean_old-wheel_bias(roll_state)
            mean=mean+drive_wave
            mean=mean-p['turn_roll']*help_turn/.081
            turn=turn+steer_wave
            changing=smooth(diff.abs().amax(1,True)/.022)
            trim=p['drive_steer']+p['drive_entry']*changing+p['narrow_steer']*narrow
            turn=turn+(1.-step)*smooth(vx.abs()/.028)*trim
            turn=turn+glide_early*p['glide_steer_early']+glide_mid*p['glide_steer_mid']
            turn=turn+p['wheel_mix']*(wz_cmd-wz)*side_radius/.081
            entry_turn=p['entry_steer']*(wz-omega).clamp(-.12,.12)+p['entry_speed']*turn_request
            turn=turn+launch*entry_turn.clamp(-.50,.50)
            turn=turn+transferring*p['acquire_steer']*turn_request
            turn=turn+assist_drive+pivot_rate
            roll=p['acquire_drive']*turn_request-p['acquire_damp']*odom_x
            roll=roll+p['acquire_tilt']*wy+p['acquire_roll']*pitch
            mean=mean-acquire*roll.clamp(-.03,.03)/.081
            # Wheel velocity is observable even at low forward speeds. The
            # previous common wheel target implements a leaky integral of
            # rolling speed error. Do not wind up at rest or during stepping.
            actual=obs[:,37:41].mean(1,True)*20.
            actual=actual-p['drive_odom']*(actual+odom_x/.081)
            pred=mean_old-mean
            # On entry the previous command can be a nonzero factory
            # wheel bias. It provides no estimate of rolling resistance.
            antiwind=torch.where(pred.abs()>p['drive_cap']*1.05,p['drive_odom'],torch.zeros_like(pred))
            correction=(1.-p['forget'])*pred*(1.-antiwind)+p['integral']*(mean-actual)
            correction=correction+p['drive_p']*(mean-actual-pred*(1.-antiwind))
            correction=correction.clamp(-p['drive_cap'],p['drive_cap'])
            # Once the previous wheel demand has already exceeded the
            # target, a persistent mean wheel shortfall is evidence of
            # resistance. Track more closely without amplifying the first
            # acceleration sample, where the same shortfall is normal.
            drag=obs[:,37:41].mean(1,True)*20.-mean_old
            rolling_short=smooth((drag-p['drag_floor'])/p['drag_span'])
            overdrive=smooth((-pred-p['drag_reserve'])/.018)
            assist=p['drag_assist']*smooth((vx-.012)/.024)*(1.-step)*rolling_short*overdrive
            assisted=(1.-p['drag_leak'])*pred+p['drag_gain']*(mean-actual)
            # With the front axle already above the rear, allow a small
            # additional common wheel-speed request under resistance.
            # Reuse the speed-error integrator. On release, the slew and
            # overrun corrections still apply. No simulator geometry.
            up=smooth((-pitch-p['crest_start'])/p['crest_range'])
            lift=up*smooth((drag-p['crest_drag'])/.17)*p['crest_extra']
            # Count persistent high drag only during forward rolling.
            # The two right wheels carry opposing adjustments up to
            # 0.018 rad/s each. This projection cannot be used by both
            # the counter and the optional course integrator.
            stall=(p['stall_limit']>.5)&(p['course_gain']<=0.)&(step<.0001)&(vx>.026)
            speed=obs[:,37:41].mean(1,True)*20.
            timer=(old_bias/.018).clamp(0.,1.)
            stuck=(speed.abs()<.17)&((drag>.81)|(timer>.68))
            tick=.02/p['stall_time']
            age=torch.where(stuck,timer+tick,timer-.048).clamp(0.,1.)*stall.float()
            extra_push=p['stall_help']*smooth((age-.04)/.08)
            lift=torch.maximum(lift,extra_push)
            assisted=torch.maximum(-p['drive_cap']-lift,torch.minimum(p['drive_cap'],assisted))
            braking=(1.-p['coast_drop'])*pred+p['coast_gain']*(mean-actual)
            mean=mean+p['speed_feedback']*smooth(vx.abs()/.016)*(1.-step)*correction
            mean=mean+assist*(assisted-p['speed_feedback']*correction)
            # A downhill roll can exceed the target even when rolling
            # resistance is small. Require the slope, measured wheel
            # overrun and target-speed error to agree before braking.
            coast=smooth((-drag-p['drag_floor'])/p['drag_span'])
            coast=coast*smooth((pred-p['drag_reserve'])/.018)
            coast=coast*smooth((vx-.012)/.024)*(1.-step)*grade_gate*(slope<0.).float()
            braking=torch.maximum(-p['drive_cap'],torch.minimum(p['drive_cap'],braking))
            mean=mean+p['coast_brake']*coast*(braking-p['speed_feedback']*correction)
            # Ease off when extra effort produces no motion. Retire the
            # correction after a release, stop, or command change.
            relief=smooth((age-.76)/.24)
            mean=mean+relief*(-p['stall_hold']-mean).clamp_min(0.)
            mean=mean-(~ready).float()*uphill
            # Like the rolling correction, keep the leaky integral in
            # the previous wheel command and bound its authority.
            x_err=(odom_x-vx-grade_spin*forward_correction).clamp(-.09,.09)/.081
            corr_x=(1.-p['x_leak'])*(mean_old-mean)+p['x_loop']*x_err
            gain=smooth(p['x_loop']/.012)*step*ready.float()
            bound_x=.19+(1.-share)*(p['spin_cap']-.19)
            mean=mean+gain*torch.maximum(-bound_x,torch.minimum(bound_x,corr_x))
            side_nom=wz*side_radius/.081
            corr=(1.-p['yaw_forget'])*(turn_old-side_nom)+p['yaw_integral']*yaw_error*side_radius/.081
            turn=turn+p['yaw_feedback']*step*corr.clamp(-.22,.22)
            # During a sustained forward roll the left/right speed
            # difference can integrate the measured yaw rate. Keep the
            # initial wheel ramp and other gaits independent of this term.
            cruise=(1.-smooth(changing/p['roll_switch']))*(1.-step)*smooth((vx-.012)/.021)
            prior=turn_old-p['drive_steer']
            target=(1.-p['roll_forget'])*prior-p['roll_i']*omega.clamp(-.14,.14)
            limit=p['roll_bound']
            adjust=torch.maximum(-limit,torch.minimum(limit,target))
            turn=turn+cruise*smooth(p['roll_i']/.03)*(p['drive_steer']+adjust-turn)
            turn=torch.where(stopping,stop_turn,turn)
            # A heading estimate is retained in an unused differential
            # mode. Bound both yaw feedback and the amount by which a wheel
            # can be perturbed. Release it immediately on a stall.
            straight=(p['line_gain']>.01)&(vx>.028)&(vx<.086)&((wz.abs()+vy.abs())<.0005)
            straight=straight&(step<.0001)&(p['course_gain']<=0.)&(age<=0.)&(timer<=0.)
            marker=p['line_marker']
            valid_line=rolling_pair&(old_bias<-.10*marker)&(old_bias>-1.90*marker)
            previous_angle=(old_bias/marker+1.)*.15
            observed=(yaw_world-p['line_bias']).clamp(-.18,.18)
            # Opposite wheel speeds provide a coarse yaw estimate. At
            # these speeds longitudinal slip increases the raw estimate.
            # During leg motion and at small speeds use the original gyro.
            wheel_estimate=(obs[:,37:41]*S).mean(1,True)*(20.*.081/.18)
            predicted=p['track_steer']*turn_old
            blended=predicted+p['track_wheel']*(p['track_scale']*wheel_estimate-predicted)
            knee_error=old[:,2:12:3]-meas[:,2::3]
            torque=-F*(80.*knee_error-40.*p['line_drag']*obs[:,27:37:3])
            total=p['line_front']*torque[:,:2].mean(1,True)+(1.-p['line_front'])*torque[:,2:].mean(1,True)
            load=smooth((total-p['line_force'])/p['line_span'])
            # Keep the original response during rapid motion and before
            # the legs begin to open. The two limits are independent.
            load=load*smooth((front_camber-p['line_width'])/.0027)
            load=load*(1.-smooth((observed.abs()-p['line_yaw'])/p['line_yaw']))
            margin=p['line_down']*load
            engagement=smooth((front_camber-p['track_entry']+margin*p['line_track'])/p['track_span'])
            engagement=engagement*smooth((actual.abs()-.25)/.26)
            engagement=engagement*smooth((p['track_limit']-observed.abs())/(p['track_limit']*.5))
            engagement=engagement*smooth((.20-r.abs()-pitch.abs())/.09)
            # When the chassis oscillates or the wheel estimate disagrees
            # with the gyro, rely less on the rolling model. The limit is in
            # radians per second. Estimate motion from onboard signals only.
            shake=wx.abs()+wy.abs()
            quiet=1.-p['track_noise']*smooth((shake-p['track_bound'])/p['track_bound'])
            turn_event=smooth((observed.abs()-p['track_window'])/p['track_window'])
            slip=smooth(((wheel_estimate-observed).abs()-p['track_band'])/p['track_band'])
            quiet=quiet*(1.-p['track_error']*turn_event)*(1.-p['track_guard']*slip)
            gain=quiet+(1.-quiet)*p['track_sense']
            engagement=engagement*gain
            blended=blended+p['track_trim']
            agreement=torch.maximum(-p['track_clip'],torch.minimum(p['track_clip'],blended-observed))
            observed=observed+p['track_mix']*engagement*agreement
            acquired=torch.where(valid_line,(1.-p['line_leak'])*previous_angle+.02*observed,
                                 .02*p['line_start']*observed*marked.float())
            acquired=acquired.clamp(-.13,.13)
            wheel_update=p['line_gain']*acquired+p['line_damp']*observed
            wheel_cap=p['line_cap']
            wheel_update=torch.maximum(-wheel_cap,torch.minimum(wheel_cap,wheel_update))
            release=smooth((front_camber-p['line_entry']+margin)/p['line_hold'])
            turn=torch.where(straight,turn-release*wheel_update,turn)
        slew=p['drive_slew']
        mean=mean_old+torch.maximum(-slew,torch.minimum(mean-mean_old,slew))
        if self.adaptive:
            steered=memory-ratio*(mean-common0)
            turn=turn+blend*(steered.clamp(-.56,.56)-turn)
        limited_turn=turn_old+(turn-turn_old).clamp(-.18,.18)
        if self.adaptive:
            extra=p['takeoff_slew']*push*turn_request.abs()
            limited_turn=limited_turn+extra*(turn-limited_turn).clamp(-.26,.26)
            # A hard limit applied *before* the right-wheel compensation
            # acts on only one of the two terms in old_turn. Repeating the
            # resulting small bias can turn a lateral walk into an arc.
            # Limit the combined request below, after computing the slip.
            project=p['side_project']*blend*(p['x_center']<=.55).float()
            turn=limited_turn+project*(turn-limited_turn)
        else:
            turn=limited_turn
        w_des=mean+S*turn+radius*amplitude*(D*new_c+F*new_s)
        if self.adaptive:
            # The two right wheels share this adjustment. That leaves the
            # two gait-phase components unchanged. Bound the additional
            # target speed to prevent runaway when a tire loses contact.
            follow=(obs[:,38:39]*20.-w_des[:,1:2]).clamp(-.65,.65)
            frame_rate=(obs[:,29:30]+obs[:,30:31])*20.
            vh=obs[:,29:30]*20.
            vk=obs[:,30:31]*20.
            dh=(q_des[:,4:5]-q_prev[:,4:5])*50.
            dk=(q_des[:,5:6]-q_prev[:,5:6])*50.
            fh=(q_des[:,4:5]-meas[:,4:5])*80.-2.*vh
            fk=(q_des[:,5:6]-meas[:,5:6])*80.-2.*vk
            friction=vh*p['fr_h_speed']+vk*p['fr_k_speed']+dh*p['fr_h_delta']+dk*p['fr_k_delta']
            friction=friction+fh*p['fr_h_force']+fk*p['fr_k_force']+wy*p['fr_pitch']
            # Use the observed difference between the preceding right wheel
            # setpoint and its speed, and compensate motion of its axle.
            last_slip=(wheels[:,1:2]-obs[:,38:39]*20.).clamp(-.5,.5)
            friction=friction+p['fr_memory']*last_slip+p['fr_turn']*omega+p['fr_roll']*wx
            friction=friction+p['fr_abd']*obs[:,28:29]*20.+p['fr_abd_delta']*(q_des[:,3:4]-q_prev[:,3:4])*50.
            drift=(follow*p['follow_wheel']+frame_rate*p['follow_rate']+friction.clamp(-.18,.18)).clamp(-.33,.33)
            # During lateral translation the wheel can roll with pitch
            # under load, or follow its existing speed in swing. Estimate
            # contact softly from commanded knee effort. Account for the
            # old speed error separately during the initial transfer.
            loaded=((-fk-.35)/2.6).clamp(0.,1.)
            tilt_term=wy*p['fr_loaded_pitch']+wx*p['fr_loaded_roll']+dh*p['fr_loaded_change']
            airborne=p['fr_free_speed']*(follow-drift)
            airborne=airborne+p['fr_free_slip']*last_slip+p['fr_free_load']*loaded
            compensation=loaded*tilt_term+(1.-loaded)*airborne
            start_term=p['fr_start_slip']*last_slip+p['fr_start_thigh']*loaded*fh
            start_term=start_term+loaded*(p['fr_start_pitch']*vh+p['fr_start_knee']*vk+
                                          p['fr_start_lean']*obs[:,4:5])
            start_term=start_term+(1.-loaded)*p['fr_start_free']*(follow-drift)
            other=(q_des[:,1:2]-q_prev[:,1:2]+.59*(q_des[:,2:3]-q_prev[:,2:3]))*50.
            extra=p['axle_front']*other+p['axle_speed']*vh+p['axle_loaded']*(follow-drift)
            clear=p['axle_slip']*last_slip+p['axle_unloaded']*(follow-drift)
            start_term=start_term+loaded*extra+(1.-loaded)*clear+p['axle_lean']*obs[:,4:5]
            correction=ready.float()*compensation+(1.-ready.float())*start_term
            drift=(drift+step*share*correction.clamp(-.096,.096)).clamp(-.33,.33)
            follow_pair=ready.float()*p['front_roll_d']+(~ready).float()*p['front_roll_e']
            change=follow_pair*(follow+last_slip-drift)
            drift=(drift+step*share*change.clamp(-.058,.058)).clamp(-.33,.33)
            # The bias below changes the steering component by up to
            # .33 rad/s per tick, larger than the .18 slew above. Fade
            # assistance if it would keep driving away from zero. Keep
            # the two gait-phase components and corrective motion intact.
            fade=smooth((turn.abs()-p['steer_onset'])/.42)
            drift=drift*(1.-p['steer_guard']*fade*(turn*drift<0.).float())
            w_des=w_des+.5*((1.-S)-(1.+S)*p['x_center'])*step*drift
            actual_step=(w_des*S).mean(1,True)-turn_old
            excess=actual_step-actual_step.clamp(-.18,.18)
            # Subtracting epsilon from steering and adding epsilon/ratio
            # to common velocity leaves the steering observer unchanged.
            # At extreme state transitions keep the steering bound and
            # cap the extra common roll to prevent a large speed request.
            w_des=w_des+project*(excess.clamp(-.28,.28)/ratio-excess*S)
            # Retire the two differential rolling modes gradually when
            # changing to straight-line drive from the factory stance.
            decay=p['drive_decay']*(1.-step)*smooth(vx.abs()/.022)
            prev_mode=(wheels-wheels.mean(1,True)-S*turn_old).clamp(-1.7,1.7)
            w_des=w_des+decay*prev_mode
            # Preserve mean wheel speed and redistribute the additional
            # steering effort within the right pair. Never add to the
            # existing phase carrier of a lateral or turning step.
            bias_wheel=.5*F*(1.-S)*steer_i
            corrected=mean+S*(turn+p['course_ratio']*steer_i)+bias_wheel
            w_des=torch.where(course>=1.,corrected,w_des+course*(corrected-w_des))
            memory=mean+S*turn+.009*F*(1.-S)*age
            w_des=torch.where(stall&((age>0.)|(timer>0.)),memory,w_des)
            # The two right wheels receive equal and opposite offsets.
            # The mean left-right speed difference still sets the yaw demand.
            code=marker*(acquired/.15-1.)
            stored_line=mean+S*turn+.5*F*(1.-S)*code
            stored_line=stored_line+roll_ease*p['ease_x']
            w_des=torch.where(straight,stored_line,w_des)
            # All four wheels get the same small correction. Leave the
            # two phase carriers and differential steering unchanged.
            # Read back exactly the value the next observation will see.
            # The effort limit, position-increment limit and SDK rounding
            # can all move the result off the intended projection.
            raw_legs=(q_des-self.zero[:,:12])/self.scale[:,:12]
            issued=(raw_legs*LEG_GRID).round()/LEG_GRID
            coded_trim=self.retain_turn(raw_legs,trim_state,self.trim_pattern)
            issued=torch.where(trimming,coded_trim,issued)
            measured=(issued*self.scale[:,:12]*self.side_mode).sum(1,True)
            stored=((measured-p['side_roll_ref'])/p['side_roll_span']).clamp(-1.,1.)
            w_des=w_des+wheel_bias(stored)*(progress>=.9999).float()
        result=(torch.cat([q_des,w_des],1)-self.zero)/self.scale
        if self.adaptive:
            legs=torch.round(result[:,:12]*LEG_GRID)/LEG_GRID
            compact=self.retain_turn(result[:,:12],lateral_i)
            legs=torch.where(retain&(progress>=.9999),compact,legs)
            legs=torch.where(trimming,coded_trim,legs)
            # Rounding by two quarter-grid digits changes a leg setpoint
            # by at most two grid units. No additional wheel drive is used.
            entry_code=self.retain_turn(result[:,:12],deficit/.08,self.opening_pattern)
            legs=torch.where(eligible,entry_code,legs)

            arc_code=self.retain_turn(result[:,:12],arc_lag/.085,self.arc_pattern)
            legs=torch.where(arc_record,arc_code,legs)

            output=torch.cat([legs,result[:,12:]],1)
            return hub_adjust(obs,output,self.scale,p,S)
        return result

class MotionPolicy(nn.Module):
    def __init__(self,params=None,prior='models/prior/inverse7.pt',adaptive=False):
        super().__init__()
        self.official=official_net()
        self.low=Stride(prior,adaptive=adaptive)
        self.register_buffer('params',param_table()[2:] if params is None else params.float().clone())
    def forward(self,obs):
        v=obs[:,6:9]
        speed=(v.square().sum(1,keepdim=True)+1.e-12).sqrt()
        lateral=v[:,1:2].abs()
        turning=v[:,2:3].abs()*.82
        walk=smooth((lateral+turning)/.022)
        part=turning/(lateral+turning).clamp(min=.00001)
        params=motion_parameters(self.params[0:1],self.params[1:2],self.params[2:3],walk,part)
        base=self.official(obs)
        alt=self.low(obs,params)
        tilt=obs[:,3:5].square().sum(1,keepdim=True)
        gate=smooth((speed-.002)/.016)*smooth((.19-speed)/.105)*smooth((.075-tilt)/.05)
        # An exact factory branch for idle, ordinary speeds and large tilt.
        return torch.where(gate<=0.,base,torch.where(gate>=1.,alt,base+gate*(alt-base)))
