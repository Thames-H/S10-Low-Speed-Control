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
    fade=smooth((step_schedule(vy,vx,wz)-.034)/.012)*smooth((.074-vy)/.016)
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


# Travel from the wider standing pose to the side-stepping gait.
LAT_GRID=19
LAT_BLOCKS={'glide':.018,'spin':.014,'drive':.34,'steer':.29,'tilt':.020}
LAT_BEGIN=len(CONFIG)
for field,width in LAT_BLOCKS.items():
    for i in range(LAT_GRID+1):
        CONFIG['lat_%s_%02d'%(field,i)]=(-width,width,0.,0.,0.)
CONFIG.update(lat_heading=(-.32,.32,0.,0.,0.),lat_rate=(-.022,.022,0.,0.,0.),
              lat_damping=(-.06,.06,0.,0.,0.),lat_roll=(-.20,.20,0.,0.,0.),
              lat_extend=(-.19,.22,0.,0.,0.),lat_steer=(-1.35,1.35,0.,0.,0.))
# Meter, cycle offset and cycle duration. Positive height shortens a leg.
SIDE_LIFT=('fl','fr','hl','hr')
for leg in SIDE_LIFT:
    CONFIG['clear_'+leg]=(-.004,.017,0.,0.,0.)
    CONFIG['clear_time_'+leg]=(-.11,.09,0.,0.,0.)
CONFIG.update(clear_span=(.22,.57,.412,.412,.412),
              clear_prepare=(0.,1.,0.,0.,0.),clear_stance=(-.025,.025,0.,0.,0.),
              clear_force=(-.28,.28,0.,0.,0.),clear_roll=(-.19,.19,0.,0.,0.),
              clear_transfer=(-.08,.08,0.,0.,0.),clear_press=(-.003,.003,0.,0.,0.))
# Additional feedback after the first pairs of steps. A zero change
# retains the previous mapping for all inputs.
CONFIG.update(cruise_heading=(-.42,.32,0.,0.,0.),
              cruise_rate=(-.046,.044,0.,0.,0.),
              cruise_damping=(-.10,.10,0.,0.,0.),
              cruise_roll=(-.11,.11,0.,0.,0.),
              cruise_start=(.08,.89,.59,.59,.59),
              cruise_span=(.075,.71,.29,.29,.29),
              cruise_compress=(-.55,.95,0.,0.,0.),
              cruise_turn=(-1.5,1.5,0.,0.,0.),
              cruise_stroke=(-.24,.24,0.,0.,0.))
# Correct fore-aft drift during the narrow lateral stance.
CONFIG.update(carry_roll=(0.,1.,0.,0.,0.),
              carry_keep=(0.,1.,1.,1.,1.),
              carry_curve=(-.6,1.8,0.,0.,0.),
              carry_pose=(0.,1.,1.,1.,1.))
# Bound compensation to the initial stance change if tracking on
# irregular ground does not benefit from a continuing correction.
CONFIG.update(hub_tail=(0.,1.2,1.,1.,1.))
# Smooth unloading of the wheel pair on the side carrying extra load.
# The first two terms also set the extent of the neutral region.
CONFIG.update(relief_enter=(.008,.061,.021,.021,.021),
              relief_width=(.012,.092,.046,.046,.046),
              relief_other=(0.,1.,0.,0.,0.),
              relief_roll=(0.,1.,0.,0.,0.),
              relief_weight=(-.27,.20,0.,0.,0.),
              relief_diagonal=(-.14,.14,0.,0.,0.),
              relief_front=(-.003,.010,0.,0.,0.),
              relief_rear=(-.003,.014,0.,0.,0.),
              relief_right=(-.002,.009,0.,0.,0.),
              relief_swing=(-.060,.068,0.,0.,0.),
              relief_step=(-.032,.045,0.,0.,0.),
              relief_support=(-.018,.018,0.,0.,0.),
              relief_clear=(-.008,.008,0.,0.,0.),
              relief_spin=(-.012,.012,0.,0.,0.),
              relief_yaw=(-.94,.70,0.,0.,0.),
              relief_rate=(-.25,.23,0.,0.,0.),
              relief_roll_rate=(-.03,.03,0.,0.,0.),
              relief_delay=(-.065,.079,0.,0.,0.))

# Fit only on matched single-impulse replays. This module sees the
# original observation and the provisional action. Outputs have the same
# reference geometry, policy ordering and marker precision as the input.
SOFT_KEYS=tuple('soft_pair_%03d'%i for i in range(2*HUB_SIZE))
CONFIG.update(soft_joint=(0.,1.45,0.,0.,0.),soft_wheel=(0.,1.5,0.,0.,0.),
              soft_late=(0.,1.45,1.,1.,1.),soft_clip=(.5,2.2,1.,1.,1.))
CONFIG.update({k:(-6.,6.,0.,0.,0.)for k in SOFT_KEYS})

def soft_pair(obs,action,scale,p,side,progress):
    feat=hub_features(obs,action,scale)
    w=torch.cat([p[k]for k in SOFT_KEYS],1).reshape(-1,2,HUB_SIZE)
    request=(feat.unsqueeze(1)*w).sum(2)
    cap=p['soft_clip']
    a,b=torch.minimum(cap,torch.maximum(-cap,request)).split(1,dim=1)
    vx,vy,yaw=obs[:,6:9].split(1,dim=1)
    c=p['x_center']
    upright=obs[:,3:5].square().sum(1,True)
    mode=(vx.abs()+yaw.abs()<.0005)&(c>=0.)&(c<=.55)
    gate=smooth((step_schedule(vy,vx,yaw)-.034)/.012)*smooth((.074-vy)/.016)
    gate=gate*smooth((.0144-upright)/.009)*mode.float()
    gate=gate*(1.+smooth((progress-.72)/.28)*(p['soft_late']-1.))
    correction=(gate*.00146484375*p['soft_joint']*a).clamp(-.0026,.0026)
    leg=action[:,4:5]
    # Saturate with respect to both the previous goal and the measured
    # joint position, then round inward on a grid preserving both codes.
    lag=(leg-obs[:,45:46])*.25
    err=leg*.25-obs[:,13:14]
    cap_pitch=p['ratecap']
    up=torch.minimum((cap_pitch-lag).clamp_min(0.),(.075-err).clamp_min(0.))
    down=torch.maximum((-cap_pitch-lag).clamp_max(0.),(-.075-err).clamp_max(0.))
    unit=4./LEG_GRID
    ticks=torch.minimum((up/unit).floor(),torch.maximum(-(down.neg()/unit).floor(),(correction/unit).round()))
    # Right side moves together; keep quadrature phase and roll feedback.
    wheels=action[:,12:16]
    delta=(5.*(wheels-obs[:,53:57])*side).mean(1,True)
    lower=(delta-.18).clamp_max(0.)*2./(1.+c)
    upper=(delta+.18).clamp_min(0.)*2./(1.+c)
    request=(gate*.052*p['soft_wheel']*b).clamp(-.074,.074)
    wheel=torch.minimum(upper,torch.maximum(lower,request))
    v=wheels+.1*((1.-side)-(1.+side)*c)*wheel
    out=torch.cat([action[:,:4],leg+ticks*(16./LEG_GRID),action[:,5:12],v],1)
    return torch.where(mode&(gate>0.)&((p['soft_joint']>0.)|(p['soft_wheel']>0.)),out,action)

# Selected continuous coefficients of the entry law. Use the same scale
# throughout the transition. The trained parameters on a steady stride
# are always used after the end of this short window.
BRIDGE_GROUPS=('frame', 'feedback', 'wave', 'wheel', 'toe', 'pressure', 'energy')
BRIDGE_ENTRY={"hip": [0, 0.17124120891094208], "bias": [0, -0.007005305029451847], "height": [0, 0.4405330419540405], "freq": [0, 1.361501932144165], "swing": [0, 0.3796227276325226], "lift": [0, 0.003737298073247075], "width": [0, 0.3798876404762268], "y_gain": [0, 1.0249521732330322], "load": [0, 0.21820637583732605], "lead": [0, -0.009613074362277985], "roll_k": [0, 0.2693735361099243], "roll_d": [0, 0.06612839549779892], "shift": [0, 0.03315398469567299], "offset": [0, -0.04131545498967171], "ff_x": [0, -0.09027666598558426], "shape": [0, 0.7904714345932007], "extend": [0, 0.0042457785457372665], "shift_f": [0, 0.00123249099124223], "round_step": [0, 0.009042385034263134], "round_load": [0, 0.2574925720691681], "round_lift": [0, 0.009737872518599033], "loop": [1, 0.029067836701869965], "estimate": [1, 0.995427668094635], "follow_wheel": [3, 0.9435847401618958], "follow_rate": [3, -0.017849288880825043], "lowpass_knee": [5, 0.32528549432754517], "y_damp": [1, 0.07998935133218765], "lift_soft": [5, 0.15597805380821228], "sway_c1": [2, -0.00018704698595684022], "sway_s1": [2, 0.0003929763042833656], "sway_c2": [2, 0.003341363975778222], "sway_s2": [2, -0.0031567702535539865], "sway_c3": [2, -0.0016533503076061606], "sway_s3": [2, 0.0019779945723712444], "twist_c1": [2, -0.002355679403990507], "twist_s1": [2, 0.000382913276553154], "twist_c2": [2, -0.0012812534114345908], "twist_s2": [2, -0.002777052577584982], "twist_c3": [2, -0.0003082785988226533], "twist_s3": [2, 0.0015427889302372932], "knee_roll_c1": [2, -0.0004491981817409396], "knee_roll_s1": [2, 0.0006935299606993794], "knee_roll_c2": [2, -0.0011372726876288652], "knee_roll_s2": [2, 0.0015783976996317506], "knee_roll_c3": [2, 0.0018650630954653025], "knee_roll_s3": [2, 0.0009844126179814339], "knee_pitch_c1": [2, -0.0008853103499859571], "knee_pitch_s1": [2, -0.00044074057950638235], "knee_pitch_c2": [2, 0.0012547746300697327], "knee_pitch_s2": [2, 0.0013553511817008257], "knee_pitch_c3": [2, 0.0026041786186397076], "knee_pitch_s3": [2, 0.0004811833205167204], "knee_diag_c1": [2, -0.006906794384121895], "knee_diag_s1": [2, -1.393381262460025e-05], "knee_diag_c2": [2, 0.0010980091756209731], "knee_diag_s2": [2, -0.001975637162104249], "knee_diag_c3": [2, 0.0010772778186947107], "knee_diag_s3": [2, -0.002424796810373664], "balance_c1": [2, 0.0006035841652192175], "balance_s1": [2, -0.00035655646934174], "balance_c2": [2, 0.002653474686667323], "balance_s2": [2, 0.0011455225758254528], "balance_c3": [2, -0.00046296243090182543], "balance_s3": [2, -0.0007268988993018866], "roll_speed_c1": [2, -0.010425427928566933], "roll_speed_s1": [2, 0.004302326124161482], "roll_speed_c2": [2, -0.029488565400242805], "roll_speed_s2": [2, 0.0024910394567996264], "roll_speed_c3": [2, 0.0483105443418026], "roll_speed_s3": [2, -0.003155645215883851], "steer_c1": [2, 0.06635770201683044], "steer_s1": [2, -0.008187091909348965], "steer_c2": [2, -0.011274661868810654], "steer_s2": [2, -0.04325390234589577], "steer_c3": [2, 0.009398428723216057], "steer_s3": [2, -0.0564226470887661], "fr_h_speed": [3, 0.017967842519283295], "fr_k_speed": [3, -0.0457506962120533], "fr_h_delta": [3, 0.055144935846328735], "fr_k_delta": [3, 0.05583009868860245], "fr_h_force": [3, -0.008343064226210117], "fr_k_force": [3, 0.0026385344099253416], "fr_pitch": [3, -0.01015634834766388], "release_force": [5, 0.0951666459441185], "release_floor": [5, 0.5338290929794312], "release_phase": [5, -0.05164709687232971], "release_width": [5, 0.1198880523443222], "release_side": [5, 0.14251475036144257], "side_rate": [1, 0.44408756494522095], "side_limit": [1, 0.06785602867603302], "fr_memory": [3, -0.09986744076013565], "fr_turn": [3, 0.027860848233103752], "fr_roll": [3, 0.0008725852239876986], "fr_abd": [3, -0.0031267160084098577], "fr_abd_delta": [3, 0.015856914222240448], "side_leak": [1, 0.0010261739371344447], "side_gain": [1, 0.01896951161324978], "fr_loaded_pitch": [3, 0.24958711862564087], "fr_loaded_roll": [3, -0.08106501400470734], "fr_loaded_change": [3, 0.024710828438401222], "fr_free_speed": [3, 0.546863853931427], "fr_start_slip": [3, -0.11628986895084381], "fr_start_thigh": [3, -0.016042158007621765], "side_speed_limit": [1, 0.05074014142155647], "side_relax": [1, 0.0], "side_reduce": [1, 0.800000011920929], "side_lift": [1, 0.0], "side_support": [1, 0.0], "fr_start_pitch": [3, 0.04274100065231323], "fr_start_knee": [3, -0.01135722454637289], "fr_start_lean": [3, 0.20797544717788696], "fr_start_free": [3, 0.040003400295972824], "fr_free_slip": [3, -0.04121062904596329], "fr_free_load": [3, 0.0361260324716568], "side_peak": [1, 0.3199999928474426], "side_retain": [1, 0.9632882475852966], "side_roll_i": [1, 1.0399999618530273], "side_roll_leak": [1, 0.0006484683253802359], "side_roll_zero": [1, 0.00010543008102104068], "side_roll_margin": [1, 0.2533330023288727], "grade_cross": [1, 1.2400000095367432], "grade_center": [1, -0.009999999776482582], "grade_band": [1, 0.017000000923871994], "grade_late": [1, 1.100000023841858], "share_rear": [5, 0.0], "bank_shift": [1, 0.0], "bank_force": [1, 4.619999885559082], "bank_roll": [1, 0.18000000715255737], "bank_push": [1, 0.0], "bank_dwell": [1, 0.0], "bank_front": [1, 0.0], "bank_lift": [1, 0.0], "overlap": [5, 6.303074769675732e-05], "angle_fl": [5, 0.008237792178988457], "angle_hr": [5, -0.004469120409339666], "axle_speed": [3, 0.003980346955358982], "axle_front": [3, -0.13901759684085846], "axle_loaded": [3, 0.40901097655296326], "axle_slip": [3, 0.06017840653657913], "axle_unloaded": [3, 0.18333449959754944], "axle_lean": [3, -0.03678857535123825], "front_swing": [5, -0.012625527568161488], "front_symmetry": [5, 0.0017396439798176289], "front_roll_d": [3, -0.0305634718388319], "front_roll_e": [3, 0.004542436450719833], "support_round": [5, 0.0035881574731320143], "height_s": [5, -3.3161690225824714e-05], "height_c": [5, 0.00016391694953199476], "height_4s": [5, 7.592925248900428e-05], "height_4c": [5, -4.7880188503768295e-05], "head_damp": [1, 0.28218790888786316], "head_fade": [1, 0.5216431617736816], "head_cubic": [1, -0.1934901773929596], "flex_hr": [5, 0.2295338362455368], "flex_hl": [5, 0.0], "trim_gain": [4, 0.007147458381950855], "trim_hip": [4, 0.008370616473257542], "trim_width": [4, -0.011402679607272148], "trim_load": [4, 0.10384220629930496], "hub_gain": [3, 0.5799999833106995], "hub_limit": [3, 0.04500000178813934], "hub_weight_000": [3, -0.01473168097436428], "hub_weight_001": [3, -0.014104870148003101], "hub_weight_002": [3, 0.01937081851065159], "hub_weight_003": [3, -0.006297462619841099], "hub_weight_004": [3, 0.0028952995780855417], "hub_weight_005": [3, 0.006346451118588448], "hub_weight_006": [3, -0.0072273327969014645], "hub_weight_007": [3, -0.005418252199888229], "hub_weight_008": [3, -0.0015267671551555395], "hub_weight_009": [3, -0.0017245791386812925], "hub_weight_010": [3, 0.004725449252873659], "hub_weight_011": [3, 0.007541351485997438], "hub_weight_012": [3, 9.482768655288965e-05], "hub_weight_013": [3, -0.013068688102066517], "hub_weight_014": [3, 6.327390292426571e-05], "hub_weight_015": [3, -0.013313855044543743], "hub_weight_016": [3, 0.0007085640099830925], "hub_weight_017": [3, -0.010805252008140087], "hub_weight_018": [3, -0.00026380878989584744], "hub_weight_019": [3, -0.0016003069467842579], "hub_weight_020": [3, 0.0032898711506277323], "hub_weight_021": [3, -0.04920034110546112], "hub_weight_022": [3, -0.002896164311096072], "hub_weight_023": [3, 0.0035448563285171986], "hub_weight_024": [3, -0.0007864845101721585], "hub_weight_025": [3, -0.03672843426465988], "hub_weight_026": [3, 0.0046821460127830505], "hub_weight_027": [3, -0.008742998354136944], "hub_weight_028": [3, 0.029295505955815315], "hub_weight_029": [3, 0.008751219138503075], "hub_weight_030": [3, 0.013872316107153893], "hub_weight_031": [3, 0.008145750500261784], "hub_weight_032": [3, -0.029679428786039352], "hub_weight_033": [3, 0.009276460856199265], "hub_weight_034": [3, 0.007972019724547863], "hub_weight_035": [3, 0.0046582818031311035], "hub_weight_036": [3, 0.001969976117834449], "hub_weight_037": [3, 0.006715811789035797], "hub_weight_038": [3, 0.020610548555850983], "hub_weight_039": [3, -0.003554128110408783], "hub_weight_040": [3, 0.0017736656591296196], "hub_weight_041": [3, 0.0012660345528274775], "hub_weight_042": [3, -0.012403720058500767], "hub_weight_043": [3, -0.0015868016052991152], "hub_weight_044": [3, -0.00758264260366559], "hub_weight_045": [3, -0.03787435218691826], "hub_weight_046": [3, 5.4016894864616916e-05], "hub_weight_047": [3, -0.005235837306827307], "hub_weight_048": [3, -0.003406098810955882], "hub_weight_049": [3, -0.016928641125559807], "hub_weight_050": [3, -0.0043745702132582664], "hub_weight_051": [3, 0.009803328663110733], "hub_weight_052": [3, -0.01090699341148138], "hub_weight_053": [3, -0.009529384784400463], "hub_weight_054": [3, -0.011050055734813213], "hub_weight_055": [3, -0.010529267601668835], "hub_weight_056": [3, -0.026329191401600838], "hub_weight_057": [3, -0.0338803306221962], "hub_weight_058": [3, -0.01782427355647087], "hub_weight_059": [3, 0.006806678604334593], "hub_weight_060": [3, -0.002614589873701334], "hub_weight_061": [3, -0.008059481158852577], "hub_weight_062": [3, -0.003385391552001238], "hub_weight_063": [3, -0.0016580115770921111], "hub_weight_064": [3, 0.0], "hub_weight_065": [3, 0.0], "hub_weight_066": [3, 0.0], "hub_weight_067": [3, 0.0], "hub_weight_068": [3, 0.0], "hub_weight_069": [3, 0.0], "hub_weight_070": [3, 0.0], "hub_weight_071": [3, 0.0], "hub_weight_072": [3, 0.0], "hub_weight_073": [3, 0.0], "hub_weight_074": [3, 0.0], "hub_weight_075": [3, 0.0], "hub_weight_076": [3, 0.0], "hub_weight_077": [3, 0.0], "hub_weight_078": [3, 0.0], "hub_weight_079": [3, 0.0], "hub_weight_080": [3, 0.0], "hub_weight_081": [3, 0.0], "hub_weight_082": [3, 0.0], "hub_weight_083": [3, 0.0], "hub_weight_084": [3, 0.0], "hub_weight_085": [3, 0.0], "hub_weight_086": [3, 0.0], "hub_weight_087": [3, 0.0], "hub_weight_088": [3, 0.0], "hub_weight_089": [3, 0.0], "hub_weight_090": [3, 0.0], "hub_weight_091": [3, 0.0], "hub_weight_092": [3, 0.0], "hub_weight_093": [3, 0.0], "hub_weight_094": [3, 0.0], "hub_weight_095": [3, 0.0], "hub_weight_096": [3, 0.0], "hub_weight_097": [3, 0.0], "hub_weight_098": [3, 0.0], "hub_weight_099": [3, 0.0], "hub_weight_100": [3, 0.0], "hub_weight_101": [3, 0.0], "hub_weight_102": [3, 0.0], "hub_weight_103": [3, 0.0], "hub_weight_104": [3, 0.0], "hub_weight_105": [3, 0.0], "hub_weight_106": [3, 0.0], "hub_weight_107": [3, 0.0], "hub_weight_108": [3, 0.0], "hub_weight_109": [3, 0.0], "hub_weight_110": [3, 0.0], "hub_weight_111": [3, 0.0], "hub_weight_112": [3, 0.0], "hub_weight_113": [3, 0.0], "hub_weight_114": [3, 0.0], "hub_weight_115": [3, 0.0], "hub_weight_116": [3, 0.0], "hub_weight_117": [3, 0.0], "hub_weight_118": [3, 0.0], "hub_weight_119": [3, 0.0], "hub_weight_120": [3, 0.0], "hub_weight_121": [3, 0.0], "hub_weight_122": [3, 0.0], "hub_weight_123": [3, 0.0], "hub_weight_124": [3, 0.0], "hub_weight_125": [3, 0.0], "compliance_hr": [5, 0.032502174377441406], "lat_heading": [1, 0.2850297689437866], "lat_rate": [1, 0.020027080550789833], "lat_damping": [1, 0.027775274589657784], "lat_roll": [1, 0.02910260111093521], "lat_extend": [1, -0.13328121602535248], "lat_steer": [1, 0.3649756610393524], "clear_fl": [4, -3.65659361705184e-05], "clear_time_fl": [4, 0.0], "clear_fr": [4, -4.548722699837526e-06], "clear_time_fr": [4, 0.0], "clear_hl": [4, -7.366955833276734e-05], "clear_time_hl": [4, 0.0], "clear_hr": [4, 5.249586592981359e-06], "clear_time_hr": [4, 0.0], "clear_span": [4, 0.41200000047683716], "clear_stance": [4, 7.3370160862396006e-06], "clear_force": [4, -0.00014773277507629246], "clear_roll": [4, -9.56583971856162e-06], "clear_transfer": [4, 3.124754221062176e-05], "clear_press": [4, 3.271267814852763e-06], "cruise_heading": [1, -0.19213709235191345], "cruise_rate": [1, 0.0021860525012016296], "cruise_damping": [1, 0.0068854670971632], "cruise_roll": [1, -0.008336292579770088], "cruise_start": [1, 0.6411786079406738], "cruise_span": [1, 0.24899068474769592], "cruise_compress": [1, 0.5797918438911438], "cruise_turn": [1, -0.010681689716875553], "cruise_stroke": [1, -0.03567306697368622], "carry_pose": [1, 0.4000000059604645], "hub_tail": [3, 1.0], "relief_enter": [4, 0.02979951724410057], "relief_width": [4, 0.05036930367350578], "relief_other": [4, 0.31716468930244446], "relief_roll": [4, 0.16861185431480408], "relief_weight": [4, -0.2091042399406433], "relief_diagonal": [4, 0.008321704342961311], "relief_front": [4, 0.003593538887798786], "relief_rear": [4, 0.004341482184827328], "relief_right": [4, 0.0029643273446708918], "relief_swing": [4, 0.019163228571414948], "relief_step": [4, -0.008742861449718475], "relief_support": [4, -0.00043002591701224446], "relief_clear": [4, -0.005788056179881096], "relief_spin": [4, 0.0011969137703999877], "relief_yaw": [4, -0.48672953248023987], "relief_rate": [4, -0.0698620155453682], "relief_roll_rate": [4, 0.008930974639952183], "soft_joint": [6, 0.0], "soft_wheel": [6, 0.0], "soft_late": [5, 0.0], "soft_clip": [5, 0.0]}
CONFIG.update({'bridge_'+k:(0.,1.,0.,0.,0.)for k in BRIDGE_GROUPS})
CONFIG.update(bridge_end=(.44,1.,1.,1.,1.),bridge_span=(.075,.91,.27,.27,.27))

# Coefficients in radians. Paired lateral motion has two support
# exchanges per cycle. Enable these small feedforward corrections
# only after the entry posture is mostly established.
CADENCE_FIELDS=('together','twist','wide','fold','tilt','height')
CADENCE_FREQ=('c1','s1','c2','s2','c3','s3','c4','s4')
CADENCE_BEGIN=len(CONFIG)
for field in CADENCE_FIELDS:
    for term in CADENCE_FREQ:
        bound=.015 if field=='together' else .009
        CONFIG['cadence_'+field+'_'+term]=(-bound,bound,0.,0.,0.)
CADENCE_END=len(CONFIG)
CONFIG.update(cadence_early=(.37,.94,.71,.71,.71),cadence_span=(.05,.46,.28,.28,.28),
    cadence_load=(-1.,1.,0.,0.,0.),cadence_gate=(0.,1.,0.,0.,0.),
    cadence_odom=(-.08,.085,0.,0.,0.),cadence_imu=(-.043,.041,0.,0.,0.))

# Shared phase and feedback units must remain constant through gain
# scheduling. Constants are populated by the offline training utility.
CONFIDENCE_FIXED={"entry": 2.5999560356140137, "rise": 0.2806744873523712, "initial_phase": 0.20937767624855042, "quadrature": 0.5659999847412109, "side_project": 1.0, "side_integral": 1.0, "head_range": 0.47640860080718994, "side_cap": 0.053978580981492996, "x_gain": 1.0, "ff_x": -0.09067165106534958, "x_center": 0.3190752863883972, "side_roll_cap": 0.8500000238418579, "side_roll_margin": 0.2533299922943115, "side_roll_ref": 0.01576000079512596, "side_roll_span": 0.00120449997484684, "carry_roll": 1.0, "carry_keep": 1.0, "side_hold": 1.0, "trim_roll": 1.0, "loop": 0.028620099648833275}
CONFIDENCE_BASE={"hip": 0.17386864125728607, "bias": -0.006112763658165932, "height": 0.4406849443912506, "freq": 1.3564049005508423, "swing": 0.379566490650177, "lift": 0.0035450735595077276, "width": 0.3731236159801483, "y_gain": 1.0213854312896729, "load": 0.2138417661190033, "lead": -0.010293290950357914, "roll_k": 0.2633351981639862, "roll_d": 0.062309205532073975, "shift": 0.03399617224931717, "offset": -0.04202071577310562, "shape": 0.8373943567276001, "adapt": 0.5336682200431824, "extend": 0.004314677324146032, "shift_f": 0.0027004822622984648, "trim_fl_x": -1.2343171834945679, "trim_fl_y": -0.3385709822177887, "trim_fl_knee": 0.19813846051692963, "trim_fr_x": 0.4866548180580139, "trim_fr_y": 0.30636540055274963, "trim_fr_knee": 0.5557522773742676, "trim_hl_x": -0.7830381393432617, "trim_hl_y": 0.04995567351579666, "trim_hl_knee": 0.001310102641582489, "trim_hr_x": 0.8438256978988647, "trim_hr_y": 0.24606351554393768, "trim_hr_knee": -0.21349585056304932, "round_step": 0.01392426248639822, "round_load": 0.2578870356082916, "round_lift": 0.006034017540514469, "estimate": 0.9969539046287537, "soft_pitch": 0.6413390040397644, "soft_limit": 0.25, "follow_wheel": 0.9540914297103882, "follow_rate": -0.025661900639533997, "lowpass_knee": 0.3240702152252197, "y_damp": 0.07265885174274445, "lift_soft": 0.17013168334960938, "lift_front": 0.8308153748512268, "sway_c1": -0.00025803802418522537, "sway_s1": 0.0009137376327998936, "sway_c2": 0.003262826008722186, "sway_s2": -0.0028119829948991537, "sway_c3": -0.001670764060690999, "sway_s3": 0.002343422034755349, "twist_c1": -0.0024522258900105953, "twist_s1": 0.00033636236912570894, "twist_c2": -0.0009873808594420552, "twist_s2": -0.0024740812368690968, "twist_c3": -0.00029431399889290333, "twist_s3": 0.0019136782502755523, "knee_roll_c1": -0.0005487140733748674, "knee_roll_s1": 0.0008019169908948243, "knee_roll_c2": -0.0009514610865153372, "knee_roll_s2": 0.0019443354103714228, "knee_roll_c3": 0.002180063631385565, "knee_roll_s3": 0.0011489264434203506, "knee_pitch_c1": -0.0001822522172005847, "knee_pitch_s1": -0.0002852176548913121, "knee_pitch_c2": 0.0013459728797897696, "knee_pitch_s2": 0.0014281074982136488, "knee_pitch_c3": 0.002312113530933857, "knee_pitch_s3": 9.001455327961594e-05, "knee_diag_c1": -0.007192439865320921, "knee_diag_s1": -0.00026097375666722655, "knee_diag_c2": 0.0014009156730026007, "knee_diag_s2": -0.0019124035025015473, "knee_diag_c3": 0.00012102127948310226, "knee_diag_s3": -0.0023048941511660814, "balance_c1": 0.0008745667873881757, "balance_s1": -0.000386102037737146, "balance_c2": 0.0028980730567127466, "balance_s2": 0.001083706272765994, "balance_c3": -0.00027921205037273467, "balance_s3": -0.0008562866714783013, "roll_speed_c1": -0.004390039015561342, "roll_speed_s1": 0.006982805673032999, "roll_speed_c2": -0.038896311074495316, "roll_speed_s2": 0.0015626719687134027, "roll_speed_c3": 0.03852509334683418, "roll_speed_s3": -0.03359440341591835, "steer_c1": 0.06364676356315613, "steer_s1": -0.00867487769573927, "steer_c2": -0.009617364965379238, "steer_s2": -0.018243517726659775, "steer_c3": 0.01292495895177126, "steer_s3": -0.06396754086017609, "fr_h_speed": 0.006993003189563751, "fr_k_speed": -0.050162628293037415, "fr_h_delta": 0.05005476996302605, "fr_k_delta": 0.05365406721830368, "fr_h_force": -0.00776957580819726, "fr_k_force": 0.0030454418156296015, "fr_pitch": -0.0023342131171375513, "release_force": 0.089082732796669, "release_floor": 0.47084224224090576, "release_phase": -0.05004189535975456, "release_width": 0.11707720905542374, "release_limit": 0.02800000086426735, "release_side": 0.150775745511055, "entry_diag": -0.11140917986631393, "entry_load": -0.03287916257977486, "entry_height": -0.002848031697794795, "steer_guard": 1.0, "steer_onset": 1.149999976158142, "side_rate": 0.4381880462169647, "side_bend": 0.0, "side_roll": 0.0, "side_level": 0.017999999225139618, "side_limit": 0.06654857099056244, "fr_extend_soft": 0.4101109504699707, "fr_extend_max": 3.952694892883301, "fr_memory": -0.10533472895622253, "fr_turn": 0.027626339346170425, "fr_roll": 0.010593290440738201, "fr_abd": 0.009672864340245724, "fr_abd_delta": 0.017324287444353104, "balance_start": 0.12600000202655792, "balance_range": 0.08500000089406967, "balance_bend": 8.0, "balance_width": 0.0, "balance_load": -0.11900000274181366, "balance_filter": -0.009999999776482582, "balance_lift": 0.0, "balance_yaw": -0.02500000037252903, "side_leak": 0.0009792427299544215, "side_gain": 0.019657814875245094, "side_stroke": 0.0, "fr_loaded_pitch": 0.2523309886455536, "fr_loaded_roll": -0.10139983892440796, "fr_loaded_change": 0.029879577457904816, "fr_free_speed": 0.5248445272445679, "fr_start_slip": -0.1278177797794342, "fr_start_thigh": -0.015864107757806778, "side_speed": 1.0, "side_speed_limit": 0.0482163205742836, "side_turn_limit": 0.05999999865889549, "side_angle": 0.14000000059604645, "side_relax": 0.0190106313675642, "side_reduce": 0.8422592878341675, "side_lift": -1.7777138054952957e-05, "side_support": -0.028347628191113472, "abduct_gain": 1.2300000190734863, "abduct_roll": 0.0, "abduct_support": 0.44999998807907104, "abduct_load": -0.11999999731779099, "abduct_trim": -0.20999999344348907, "abduct_slow": 0.9200000166893005, "fr_start_pitch": 0.04110431298613548, "fr_start_knee": -0.002535259583964944, "fr_start_lean": 0.20111757516860962, "fr_start_free": 0.04188067466020584, "fr_free_slip": -0.060378532856702805, "fr_free_load": 0.04521287977695465, "side_peak": 0.3604586124420166, "side_retain": 0.9660705327987671, "intro_close": -0.00802796334028244, "intro_center": 0.007047996390610933, "intro_fl": 1.167090892791748, "intro_fl_mid": -0.3927006721496582, "intro_hr": -0.15121054649353027, "intro_hr_mid": -0.28569793701171875, "intro_pair": 0.012555070221424103, "intro_pair_mid": -0.010626547038555145, "intro_knee": 0.0042638033628463745, "intro_knee_mid": -0.0030424301512539387, "intro_lift": 0.00023357418831437826, "intro_extend": -0.0002764078963082284, "intro_sag": -0.061188288033008575, "intro_follow": 0.11344602704048157, "intro_soft": 0.1450217068195343, "plant_share": 0.0, "plant_pair": 0.005636574700474739, "plant_hl": 0.05810502916574478, "plant_fr": -1.248626947402954, "plant_hl_mid": 0.6739708781242371, "plant_fr_mid": -0.9370026588439941, "plant_swing": 0.007326181977987289, "plant_support": 0.015382951125502586, "plant_upper": 7.629580020904541, "plant_relax": 0.40215644240379333, "plant_relax_hl": 0.1382388025522232, "plant_speed": 0.2760847508907318, "plant_release": 0.7114967107772827, "onset_freq": 0.30408602952957153, "onset_rate": 0.19745272397994995, "onset_cap": 0.0021734731271862984, "onset_center": 0.00642602751031518, "onset_level": -0.032174721360206604, "onset_pitch": 0.005869555287063122, "onset_lag": -0.03967185318470001, "onset_lead": 0.028037413954734802, "onset_shift": -0.03203845024108887, "onset_front": 0.03141821175813675, "onset_width": -0.004638003185391426, "onset_thigh": -0.025005551055073738, "onset_fold": 0.013591828756034374, "onset_lean": -0.02876812033355236, "onset_tilt": -0.08605704456567764, "onset_twist": 0.006255725864320993, "onset_unload": -0.06205418333411217, "side_roll_i": 1.0399999618530273, "side_roll_leak": 0.0006500000017695129, "side_roll_zero": 0.00011000000085914508, "grade_cross": 0.9686627984046936, "grade_center": -0.007733654230833054, "grade_band": 0.017924100160598755, "grade_late": 0.997211754322052, "share_rear": 0.016099564731121063, "bank_shift": -0.2911691665649414, "bank_force": 5.0, "bank_roll": -0.024788139387965202, "bank_push": -0.011446990072727203, "bank_dwell": 0.09457225352525711, "bank_front": -0.0613095723092556, "bank_lift": -0.017639433965086937, "overlap": 0.0053938343189656734, "overlap_diagonal": -0.0001528502907603979, "angle_fl": 0.008058486506342888, "angle_hr": -0.003247555810958147, "abduct_spin": 0.0, "axle_entry": -0.00047481339424848557, "axle_step": -0.0006993573042564094, "axle_couple": 0.5562693476676941, "axle_pair": 0.01149752177298069, "axle_limit": 0.00800000037997961, "axle_speed": 0.011277526617050171, "axle_front": -0.14651237428188324, "axle_loaded": 0.3980083763599396, "axle_slip": 0.08325716108083725, "axle_unloaded": 0.20053890347480774, "axle_lean": -0.09996654838323593, "front_swing": -0.019277863204479218, "front_symmetry": 0.0, "front_roll_d": -0.011681251227855682, "front_roll_e": -0.017723217606544495, "support_round": -0.009111850522458553, "support_pulse": 0.008900290355086327, "height_s": -5.7785295211942866e-05, "height_c": 0.00016975276230368763, "height_4s": 7.49117461964488e-05, "height_4c": -3.782859130296856e-05, "balance_rear_gain": 0.0, "balance_rear_limit": 1.5, "balance_rear_pair": 0.7300000190734863, "balance_rear_transfer": 0.0, "balance_front_gain": 0.0, "balance_front_limit": 1.159999966621399, "balance_front_knee": 0.14000000059604645, "balance_front_pair": 0.0, "balance_release_fl": 0.0, "balance_rear_offset": 0.0, "balance_front_offset": 0.0, "balance_deadband": 0.003100000089034438, "balance_slope_width": 0.008999999612569809, "balance_cap": 0.012000000104308128, "balance_damping": 0.5299999713897705, "head_pose": 1.0, "head_start": 0.9059978723526001, "head_early": 0.0371386781334877, "head_max": 0.8899999856948853, "head_damp": 0.31391894817352295, "head_fade": 0.5288890600204468, "head_cubic": -0.2262907773256302, "flex_hr": 0.21999619901180267, "flex_fl": 0.0, "flex_hl": 0.00341888889670372, "trim_center": 0.010928585194051266, "trim_gain": 0.007107697892934084, "trim_gap": 0.001462716842070222, "trim_span": 0.007121497765183449, "trim_hip": 0.00891038402915001, "trim_width": -0.012930387631058693, "trim_load": 0.10599999874830246, "trim_sag": 0.04694057255983353, "trim_lift": 0.0, "trim_round": 0.0, "trim_hold": -0.00041082926327362657, "trim_push": -9.39438832574524e-05, "trim_limit": 0.744495689868927, "hub_gain": 0.3133280575275421, "hub_limit": 0.06695874780416489, "compliance_hr": 0.028736118227243423, "depart_early": 0.2700628340244293, "depart_middle": 1.159632682800293, "depart_end": 0.7264993786811829, "depart_rate": -0.026672065258026123, "depart_damp": -0.00011486253788461909, "depart_odometry": 0.0, "depart_spin": -4.0097147575579584e-05, "depart_arm": 0.04699999839067459, "depart_fade": 0.9599999785423279, "depart_stance": 0.0050100176595151424, "depart_relief": 0.0, "depart_threshold": 4.0, "depart_roll": 0.0, "depart_lift": 0.0023287469521164894, "depart_bound": 0.05146774277091026, "depart_share": 0.0, "depart_slip": 0.0, "depart_trim": -0.00011714745778590441, "depart_i_entry": 1.0, "depart_i_gap": 0.017206504940986633, "depart_i_band": 0.005100099835544825, "depart_i_decay": 0.004059657920151949, "depart_i_scale": 1.033915400505066, "depart_i_base": 0.0016958023188635707, "depart_i_gamma": 0.36000001430511475, "depart_i_early": 0.29916220903396606, "depart_i_load": 0.0, "depart_i_roll": 0.0, "depart_i_flex": 0.0, "depart_i_contact": 0.003967527765780687, "lat_glide_00": -0.01348352711647749, "lat_glide_01": -0.012550870887935162, "lat_glide_02": -0.008266471326351166, "lat_glide_03": 0.0056963698007166386, "lat_glide_04": 0.0015471879160031676, "lat_glide_05": 0.0034549005795270205, "lat_glide_06": 0.01069663930684328, "lat_glide_07": 0.004909881390631199, "lat_glide_08": 0.005072218365967274, "lat_glide_09": 0.00426980946213007, "lat_glide_10": -0.002016039565205574, "lat_glide_11": 0.00031911954283714294, "lat_glide_12": -0.003930424340069294, "lat_glide_13": 0.013837036676704884, "lat_glide_14": 0.002339540049433708, "lat_glide_15": -0.00015440271818079054, "lat_glide_16": 0.0026838481426239014, "lat_glide_17": -0.0036039904225617647, "lat_glide_18": -0.0011601304868236184, "lat_glide_19": -0.005303877405822277, "lat_spin_00": -0.005205132532864809, "lat_spin_01": -0.010072862729430199, "lat_spin_02": -0.002090361900627613, "lat_spin_03": 0.011898767203092575, "lat_spin_04": 0.01171350572258234, "lat_spin_05": 0.0056164804846048355, "lat_spin_06": -0.01181644108146429, "lat_spin_07": 0.0011053455527871847, "lat_spin_08": 0.011645479127764702, "lat_spin_09": 0.013094923458993435, "lat_spin_10": -0.0009424500167369843, "lat_spin_11": -0.006277680397033691, "lat_spin_12": -0.010751266963779926, "lat_spin_13": 0.010879868641495705, "lat_spin_14": 0.005922030191868544, "lat_spin_15": -0.0014188948553055525, "lat_spin_16": -3.1868345104157925e-05, "lat_spin_17": 0.0009100771276280284, "lat_spin_18": -0.003940115217119455, "lat_spin_19": 0.0008765150560066104, "lat_drive_00": -0.027470506727695465, "lat_drive_01": 0.03468228876590729, "lat_drive_02": 0.29248619079589844, "lat_drive_03": 0.190439835190773, "lat_drive_04": -0.1949579417705536, "lat_drive_05": -0.10823097825050354, "lat_drive_06": -0.17236803472042084, "lat_drive_07": 0.009788046590983868, "lat_drive_08": -0.027677588164806366, "lat_drive_09": 0.17026878893375397, "lat_drive_10": 0.04547317326068878, "lat_drive_11": -0.16949310898780823, "lat_drive_12": -0.1439346820116043, "lat_drive_13": 0.04646218940615654, "lat_drive_14": 0.017085660248994827, "lat_drive_15": 0.1085854098200798, "lat_drive_16": 0.1073574423789978, "lat_drive_17": -0.26004770398139954, "lat_drive_18": -0.1759028136730194, "lat_drive_19": 0.05931086465716362, "lat_steer_00": -0.025808794423937798, "lat_steer_01": 0.02442883886396885, "lat_steer_02": -0.05163329839706421, "lat_steer_03": 0.11595925688743591, "lat_steer_04": 0.14447961747646332, "lat_steer_05": -0.023673243820667267, "lat_steer_06": -0.10758783668279648, "lat_steer_07": 0.0643448457121849, "lat_steer_08": -0.023753555491566658, "lat_steer_09": -0.07807774096727371, "lat_steer_10": -0.0021832939237356186, "lat_steer_11": -0.028502726927399635, "lat_steer_12": -0.08420588821172714, "lat_steer_13": 0.0540938600897789, "lat_steer_14": 0.15262223780155182, "lat_steer_15": 0.07349201291799545, "lat_steer_16": -0.04646933823823929, "lat_steer_17": -0.08403290063142776, "lat_steer_18": 0.03324826434254646, "lat_steer_19": -0.05001598969101906, "lat_tilt_00": 0.014206625521183014, "lat_tilt_01": 0.006016558036208153, "lat_tilt_02": -0.0008027919684536755, "lat_tilt_03": 0.015864530578255653, "lat_tilt_04": -0.017771374434232712, "lat_tilt_05": 0.012542354874312878, "lat_tilt_06": 0.003001282922923565, "lat_tilt_07": 0.012600059621036053, "lat_tilt_08": 0.012754696421325207, "lat_tilt_09": -0.004904183559119701, "lat_tilt_10": 0.007055338937789202, "lat_tilt_11": -0.0008933788631111383, "lat_tilt_12": 0.013078644871711731, "lat_tilt_13": -0.010150320827960968, "lat_tilt_14": -0.010192963294684887, "lat_tilt_15": 0.017212113365530968, "lat_tilt_16": 0.0007485302048735321, "lat_tilt_17": 0.0012393661309033632, "lat_tilt_18": 0.009703480638563633, "lat_tilt_19": -0.005805597174912691, "lat_heading": 0.31637126207351685, "lat_rate": 0.020990775898098946, "lat_damping": 0.028116591274738312, "lat_roll": 0.028042346239089966, "lat_extend": -0.12872985005378723, "lat_steer": 0.4023961126804352, "clear_fl": 0.001102770329453051, "clear_time_fl": 0.0029310507234185934, "clear_fr": -0.0007930326391942799, "clear_time_fr": -0.0027029775083065033, "clear_hl": 0.0007937207701615989, "clear_time_hl": 0.0047554438933730125, "clear_hr": -0.00021212940919212997, "clear_time_hr": -0.0008665000204928219, "clear_span": 0.40573373436927795, "clear_prepare": 0.0, "clear_stance": 0.00037694620550610125, "clear_force": -0.005714076105505228, "clear_roll": 0.0030609569512307644, "clear_transfer": 0.0006030647200532258, "clear_press": -0.0003034949768334627, "cruise_heading": -0.2258862406015396, "cruise_rate": 0.001452210359275341, "cruise_damping": 0.03126608207821846, "cruise_roll": -0.018291285261511803, "cruise_start": 0.5723782181739807, "cruise_span": 0.17960940301418304, "cruise_compress": 0.37102359533309937, "cruise_turn": 0.023166874423623085, "cruise_stroke": -0.1389479637145996, "carry_curve": 1.2000000476837158, "carry_pose": 0.4000000059604645, "hub_tail": 0.15355780720710754, "relief_enter": 0.020999999716877937, "relief_width": 0.04600000008940697, "relief_other": 0.0, "relief_roll": 0.0, "relief_weight": 0.0, "relief_diagonal": 0.0, "relief_front": 0.0, "relief_rear": 0.0, "relief_right": 0.0, "relief_swing": 0.0, "relief_step": 0.0, "relief_support": 0.0, "relief_clear": 0.0, "relief_spin": 0.0, "relief_yaw": 0.0, "relief_rate": 0.0, "relief_roll_rate": 0.0, "relief_delay": 0.0, "soft_joint": 0.8399999737739563, "soft_wheel": 0.7599999904632568, "soft_late": 1.0, "soft_clip": 1.5800000429153442, "bridge_frame": 0.9653193950653076, "bridge_feedback": 0.7347814440727234, "bridge_wave": 0.752311110496521, "bridge_wheel": 0.8564082980155945, "bridge_toe": 0.986853837966919, "bridge_pressure": 0.7350651025772095, "bridge_energy": 0.11559606343507767, "bridge_end": 0.8035145401954651, "bridge_span": 0.19402050971984863, "cadence_together_c1": 0.0, "cadence_together_s1": 0.0, "cadence_together_c2": 0.0, "cadence_together_s2": 0.0, "cadence_together_c3": 0.0, "cadence_together_s3": 0.0, "cadence_together_c4": 0.0, "cadence_together_s4": 0.0, "cadence_twist_c1": 0.0, "cadence_twist_s1": 0.0, "cadence_twist_c2": 0.0, "cadence_twist_s2": 0.0, "cadence_twist_c3": 0.0, "cadence_twist_s3": 0.0, "cadence_twist_c4": 0.0, "cadence_twist_s4": 0.0, "cadence_wide_c1": 0.0, "cadence_wide_s1": 0.0, "cadence_wide_c2": 0.0, "cadence_wide_s2": 0.0, "cadence_wide_c3": 0.0, "cadence_wide_s3": 0.0, "cadence_wide_c4": 0.0, "cadence_wide_s4": 0.0, "cadence_fold_c1": 0.0, "cadence_fold_s1": 0.0, "cadence_fold_c2": 0.0, "cadence_fold_s2": 0.0, "cadence_fold_c3": 0.0, "cadence_fold_s3": 0.0, "cadence_fold_c4": 0.0, "cadence_fold_s4": 0.0, "cadence_tilt_c1": 0.0, "cadence_tilt_s1": 0.0, "cadence_tilt_c2": 0.0, "cadence_tilt_s2": 0.0, "cadence_tilt_c3": 0.0, "cadence_tilt_s3": 0.0, "cadence_tilt_c4": 0.0, "cadence_tilt_s4": 0.0, "cadence_height_c1": 0.0, "cadence_height_s1": 0.0, "cadence_height_c2": 0.0, "cadence_height_s2": 0.0, "cadence_height_c3": 0.0, "cadence_height_s3": 0.0, "cadence_height_c4": 0.0, "cadence_height_s4": 0.0, "cadence_early": 0.71, "cadence_span": 0.28, "cadence_load": 0.0, "cadence_gate": 0.0, "cadence_odom": 0.0, "cadence_imu": 0.0}
CONFIG.update(
    trust_gait=(0.,1.,0.,0.,0.),trust_begin=(.0,.96,.62,.62,.62),trust_span=(.04,.75,.32,.32,.32),
    trust_angle=(.001,.036,.009,.009,.009),trust_width=(.002,.065,.018,.018,.018),
    trust_tilt=(.004,.042,.015,.015,.015),trust_roll=(.0,2.8,.73,.73,.73),
    trust_gyro=(.0,.118,.0,.0,0.),trust_pitch=(.0,2.,.0,.0,0.),
    trust_center=(-.026,.015,-.009,-.009,-.009),trust_speed=(.0,2.9,.86,.86,.86),
    trust_window=(.002,.035,.006,.006,.006),trust_drift=(.0,.128,.0,.0,0.),
    trust_floor=(.0,.72,.0,.0,0.),trust_late=(.0,1.,1.,1.,1.))

CONFIG.update(
    local_pitch=(0.,1.35,0.,0.,0.),local_hub=(0.,1.9,0.,0.,0.),
    local_mix=(0.,1.,1.,1.,1.),local_load=(0.,1.,0.,0.,0.),
    local_late=(0.,1.45,1.,1.,1.),local_warm=(0.,1.5,1.,1.,1.),
    local_stress=(0.,1.,0.,0.,0.),local_bound=(.23,1.8,1.,1.,1.))

class PairedTrim(nn.Module):
    def __init__(self,prior):
        super().__init__()
        path=Path(prior).with_name('paired506.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!='ede8c523646996aeaa41ebbb317f30a8b6313221cb252255799b7e8339365e73':
            raise ValueError('paired contact model changed')
        with np.load(path,allow_pickle=False)as source:
            for name,value in source.items():
                self.register_buffer('pair_'+name.replace('.','_'),torch.from_numpy(value))
    def forward(self,obs,action,scale,p,side,progress,active,risk):
        u=hub_features(obs,action,scale)
        v=((u-self.pair_mean)/self.pair_scale).clamp(-4.,4.)
        h1=torch.tanh(torch.nn.functional.linear(v,self.pair_0_weight,self.pair_0_bias))
        h2=torch.tanh(torch.nn.functional.linear(h1,self.pair_2_weight,self.pair_2_bias))
        w=torch.nn.functional.linear(h2,self.pair_4_weight,self.pair_4_bias)
        low,soft,fast=(1.65*torch.tanh(w/1.65)).split(2,dim=1)
        blend=low*p['local_mix']+(1.-p['local_mix'])*fast
        value=blend+p['local_load']*(soft-blend)
        late=smooth((progress-.77)/.23)
        level=p['local_warm']+(p['local_late']-p['local_warm'])*late
        level=active*level*(1.-p['local_stress']*risk)
        cap=p['local_bound']
        a,b=torch.minimum(cap,torch.maximum(-cap,value)).split(1,dim=1)
        # Right-front upper leg reference. Constrain the measured
        # position error, slew and extra displacement independently.
        leg=action[:,4:5]
        da=(.00146484375*level*p['local_pitch']*a).clamp(-.0023,.0023)
        lag=(leg-obs[:,45:46])*.25
        err=leg*.25-obs[:,13:14]
        up=torch.minimum((p['ratecap']-lag).clamp_min(0.),(.074-err).clamp_min(0.))
        down=torch.maximum((-p['ratecap']-lag).clamp_max(0.),(-.074-err).clamp_max(0.))
        unit=4./LEG_GRID
        ticks=torch.minimum((up/unit).floor(),torch.maximum(-(down.neg()/unit).floor(),(da/unit).round()))
        # A right-pair change with the matching left-pair correction
        # leaves the phase carriers and the integrated speed unchanged.
        wheels=action[:,12:16]
        c=p['x_center']
        delta=(5.*(wheels-obs[:,53:57])*side).mean(1,True)
        lower=(delta-.18).clamp_max(0.)*2./(1.+c)
        upper=(delta+.18).clamp_min(0.)*2./(1.+c)
        db=(.052*level*p['local_hub']*b).clamp(-.085,.085)
        wheel=torch.minimum(upper,torch.maximum(lower,db))
        v=wheels+.1*((1.-side)-(1.+side)*c)*wheel
        out=torch.cat([action[:,:4],leg+ticks*(16./LEG_GRID),action[:,5:12],v],dim=1)
        use=(c>=0.)&(c<=.55)&(active>0.)&((p['local_pitch']>0.)|(p['local_hub']>0.))
        return torch.where(use,out,action)

CONFIG.update(
    onset_error=(.003,.052,.014,.014,.014),onset_band=(.004,.07,.017,.017,.017),
    onset_fall=(0.,1.,0.,0.,0.),onset_roll_bias=(0.,1.7,.31,.31,.31),
    onset_begin=(.15,.83,.52,.52,.52),onset_close=(.71,1.18,1.,1.,1.),
    onset_brace=(-.28,.24,0.,0.,0.),onset_relax=(-1.22,.68,0.,0.,0.),
    onset_side=(-.035,.055,0.,0.,0.),onset_support=(-.019,.019,0.,0.,0.),
    onset_balance=(-.084,.084,0.,0.,0.),onset_pass=(-.12,.12,0.,0.,0.),
    onset_stride=(-.047,.065,0.,0.,0.),onset_camber=(-.016,.016,0.,0.,0.),
    onset_turn_bias=(-.012,.012,0.,0.,0.),onset_lift_f=(-.006,.014,0.,0.,0.),
    onset_lift_b=(-.006,.014,0.,0.,0.),onset_lift_r=(-.005,.008,0.,0.,0.),
    onset_rate_bias=(-.025,.025,0.,0.,0.),onset_give=(-.22,.24,0.,0.,0.),
    onset_clearance=(-.0008,.004,0.,0.,0.))

ENTRY_KNOTS=23
ENTRY_END=.755
ENTRY_LIMITS={'slide':.019,'heading':.015,'lean':.021,'load':.020,'roll':.24,'steer':.22,
              'front':.012,'press':.013}
ENTRY_START=len(CONFIG)
for field,cap in ENTRY_LIMITS.items():
    for i in range(ENTRY_KNOTS):
        CONFIG['begin_%s_%02d'%(field,i)]=(-cap,cap,0.,0.,0.)
ENTRY_STOP=len(CONFIG)
CONFIG.update(begin_mix=(0.,1.3,1.,1.,1.),begin_feedback=(0.,1.,0.,0.,0.),
    begin_tilt=(.004,.048,.015,.015,.015),begin_width=(.003,.064,.019,.019,.019))

AID_LIMITS={
 'min':(.003,.04,.016), 'span':(.004,.043,.016),'start':(.05,.72,.285),
 'horizon':(.63,1.14,.995),'tilt':(.004,.038,.016),'tilt_ratio':(0.,1.74,.0),
 'pitch_ratio':(.0,1.34,.0),'trim':(0.,1.,0.),'fade':(.06,.38,.165),
 'extra':(-.059,.061,.0),'fraction':(-.92,.47,.0),'move':(-.25,.29,.0),
 'lift':(-.0037,.009,.0),'extend':(-.007,.009,.0),'overlap':(-.18,.26,.0),
 'phase':(-.018,.018,.0),'width':(-.086,.08,.0),'interval':(-.059,.064,.0),
 'vertical':(-.037,.035,.0),'reach':(-.033,.031,.0),'twist':(-.012,.012,.0),
 'yaw':(-1.,.66,.0),'level':(-.12,.14,.0),'toe':(-.009,.013,.0),'rear':(-.009,.017,.0),
 'side':(-.013,.012,.0),'slip':(-.137,.10,.0),'roll':(-.024,.024,.0)}
for key,(lo,hi,x)in AID_LIMITS.items():
    CONFIG['aid_'+key]=(lo,hi,x,x,x)

WATCH={
 'use':(0.,1.,0.),'gyro':(0.,.82,.33),'angle':(0.,.84,.37),
 'roll':(0.,.94,.42),'pitch':(0.,.95,.29),'motion':(0.,.94,.35),
 'pitch_floor':(.001,.02,.0042),'roll_floor':(.002,.033,.0098),
 'gyro_floor':(.021,.142,.048),'early':(-.18,.38,.03),
 'rise':(.024,.54,.171),'relax':(.009,.31,.055),
 'floor':(.045,.72,.304),'width':(.036,.72,.235),
 'entry':(0.,1.,1.),'periodic':(0.,1.,1.),'assist':(0.,1.,1.),
 'local':(0.,1.,.0),'hold':(0.,.51,.0),'slope':(-.54,1.28,1.)}
for k,(low,high,value)in WATCH.items():
    CONFIG['watch_'+k]=(low,high,value,value,value)

SHAPE_START=len(CONFIG)
SHAPE_FIELDS=dict(slide=.009,turn=.006,spread=.006,split=.008,
      heave=.00165,roll=.00125,pitch=.0014,diagonal=.0017,center=.0035,reach=.0033)
SHAPE_TERMS=tuple(z+str(n)for n in range(1,7)for z in ('c','s'))
for name,bound in SHAPE_FIELDS.items():
    for term in SHAPE_TERMS:
        CONFIG['path_%s_%s'%(name,term)]=(-bound,bound,0.,0.,0.)
SHAPE_STOP=len(CONFIG)
CONFIG.update(path_warm=(.54,1.,.814,.814,.814),path_limit=(0.,1.,.56,.56,.56),
        path_gain=(0.,1.45,1.,1.,1.),path_gate=(0.,1.,1.,1.,1.),
        path_load=(-.65,.85,0.,0.,0.))

TERRAIN_SCALE=dict(step=.0095,track=.058,retain=.013,spin=.0018,glide=.0019,
       speed=.013,roll_rate=.0064,yaw=.21,rate=.044,heading=.38,govern=.034,
       lean=.0015,touch=.0012,lift=.00055,extend=.0005,load=.025,lead=.0047,
       width=.027,swing=.013,fl=.0013,fr=.0013,hl=.0013,hr=.0013,diagonal=.024,
       phase=.0027,stance=.003,roll=.011)
for name,scale in TERRAIN_SCALE.items():
    CONFIG['terrain_'+name]=(-3.1*scale,3.1*scale,0.,0.,0.)
CONFIG.update(terrain_begin=(.35,.72,.446,.446,.446),
         terrain_span=(.16,.5,.337,.337,.337),terrain_blend=(0.,1.35,1.,1.,1.))

PIVOT_ENTRY=dict(enable=(0.,1.,0.),phase=(-.5,.5,0.),fixed=(0.,1.,0.),
    low=(.0,.105,.052),span=(.052,.21,.134),floor=(.0,.73,.025),cap=(.54,1.,1.),
    power=(.31,1.75,.94),bias=(-.035,.035,0.),rate=(-.16,.16,0.),
    speed=(-.038,.038,0.),retain=(-.5,.5,0.),trust=(0.,1.,.5))
for name,(lo,hi,val)in PIVOT_ENTRY.items():
    CONFIG['pivot_entry_'+name]=(lo,hi,val,val,val)

LAUNCH_PARAMS=dict(use=(0.,1.,0.),phase=(-.5,.5,.46),time=(.0,.21,0.),
    width=(-3.8,3.8,0.),bias=(-.039,.039,0.),brake=(-.128,.128,0.),
    trust=(.0,.96,.159),speed=(-.055,.055,0.))
for key,(lo,hi,base)in LAUNCH_PARAMS.items():
    CONFIG['launch_'+key]=(lo,hi,base,base,base)
INCLINE_DEFAULTS=dict(on=(0.,1.,0.),rate=(.026,.63,.136),seed=(.04,1.,.49),
    bias=(-.003,.003,.00042),floor=(.0015,.011,.0038),width=(.001,.011,.0036),
    assist=(3.,36.,15.),cap=(.035,.31,.196),keep=(.21,1.88,1.13),
    zero=(-.35,.35,.06),late=(.10,1.34,.75),old=(0.,1.,.0),
    uphill=(.37,1.71,1.),settle=(.0,.38,.0))
for key,(lo,hi,value)in INCLINE_DEFAULTS.items():
    CONFIG['incline_'+key]=(lo,hi,value,value,value)
STABILIZER=dict(enable=(0.,1.,0.),floor=(.006,.047,.0137),width=(.004,.061,.0194),
    rate=(-1.21,1.44,0.),angle=(-3.9,4.4,0.),gain=(-1.23,2.4,0.),
    front=(-.037,.039,0.),twist=(-.175,.161,0.),wheel=(-1.61,2.83,0.),
    moment=(-7.3,8.3,0.),skew=(-.9,1.3,0.),velocity=(0.,.134,.0),
    lean=(-.021,.021,0.),bias=(-.019,.019,0.),step=(-.012,.019,0.),
    lift=(-.0016,.0024,0.),support=(-.113,.143,0.),unload=(-.72,1.56,0.))
for key,(lo,hi,value)in STABILIZER.items():
    CONFIG['stabilizer_'+key]=(lo,hi,value,value,value)
# Locally measured right front incremental action. The low speed
# commands are independent. No sensor, clock or output port is added.
for _key,_lo,_hi,_init in [
      ('gain',0.,1.39,0.),('load',0.,1.,0.),('ride',0.,1.,0.),
      ('hip',0.,1.39,1.),('knee',0.,1.39,1.),('side',0.,1.39,1.),('wheel',0.,1.45,1.),
      ('cap',.16,1.36,1.),('late',.0,1.27,.53),('stress',0.,1.,.76),
      ('pulse',.13,.97,.67),('span',.06,.65,.28)]:
    CONFIG['share_'+_key]=(_lo,_hi,_init,_init,_init)

class LoadPolicy(nn.Module):
    """Take a small action within a measured local contact model."""
    def __init__(self,prior):
        super().__init__()
        path=Path(prior).with_name('share525.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!='431c93723bcc652039fb70c56f19caab2e0bb35e4e32302836fb4f30cda05f7c':
            raise ValueError('Unexpected local load coefficients')
        with np.load(path,allow_pickle=False)as weights:
            for k,v in weights.items():
                self.register_buffer('load_'+k.replace('.','_'),torch.from_numpy(v))

    def forward(self,obs,action,scale,p,side,progress,active,risk):
        u=hub_features(obs,action,scale)
        v=((u-self.load_mean)/self.load_scale).clamp(-4.,4.)
        p1=torch.tanh(torch.nn.functional.linear(v,self.load_0_weight,self.load_0_bias))
        p2=torch.tanh(torch.nn.functional.linear(p1,self.load_2_weight,self.load_2_bias))
        y=torch.nn.functional.linear(p2,self.load_4_weight,self.load_4_bias)
        energy,balance,ride=(1.65*torch.tanh(y/1.65)).split(4,dim=1)
        v=energy+p['share_load']*(balance-energy)
        v=v+p['share_ride']*(ride-v)
        late=smooth((progress-p['share_pulse'])/p['share_span'])
        level=p['share_gain']*active*(1.-p['share_stress']*risk)
        z=level*(1.+late*(p['share_late']-1.))*v
        limit=p['share_cap']
        x,k,h,m=torch.minimum(limit,torch.maximum(-limit,z)).split(1,dim=1)
        # The carrier uses the low five bits. Only move targets by a
        # multiple of 32 grid points. Bound the change in physical units.
        joints=action[:,3:6]
        unit=scale[:,3:6]
        request=torch.cat([h*(.001220703125*p['share_side']),
                            x*(.00146484375*p['share_hip']),
                            k*(.00146484375*p['share_knee'])],1).clamp(-.0023,.0023)
        before=(joints-obs[:,44:47])*unit
        error=joints*unit-obs[:,12:15]
        up=torch.minimum((p['ratecap']-before).clamp_min(0.),(.073-error).clamp_min(0.))
        down=torch.minimum((p['ratecap']+before).clamp_min(0.),(.073+error).clamp_min(0.))
        period=32./LEG_GRID
        tick=unit*period
        move=torch.minimum((up/tick).floor(),torch.maximum(-(down/tick).floor(),(request/tick).round()))
        out=joints+move*period
        c=p['x_center']
        wheels=action[:,12:16]
        delta=(5.*(wheels-obs[:,53:57])*side).mean(1,True)
        lower=(delta-.18).clamp_max(0.)*2./(1.+c)
        upper=(delta+.18).clamp_min(0.)*2./(1.+c)
        update=(m*p['share_wheel']*.03125).clamp(-.048,.048)
        wheel=torch.minimum(upper,torch.maximum(lower,update))
        w=wheels+.1*((1.-side)-(1.+side)*c)*wheel
        adjusted=torch.cat([action[:,:3],out,action[:,6:12],w],dim=1)
        apply=(active>0.)&(p['share_gain']>0.)&(c>=0.)&(c<=.55)
        return torch.where(apply,adjusted,action)

# Optional harmonic compensation responds to persistent roll and load
# imbalance. The coefficients act on the same three time samples used by
# inverse dynamics, so the predicted joint derivatives remain consistent.
RIPPLE_START=len(CONFIG)
for _field,_bound in SHAPE_FIELDS.items():
    for _term in SHAPE_TERMS:
        CONFIG['ripple_%s_%s'%(_field,_term)]=(-_bound,_bound,0.,0.,0.)
RIPPLE_END=len(CONFIG)
for _name,_lo,_hi,_v in [
   ('limit',.12,.87,.284),('span',.10,.76,.405),('weight',0.,1.56,1.),
   ('bias',-.32,.42,0.),('fall',0.,1.,0.),('response',.03,.38,.105)]:
    CONFIG['ripple_'+_name]=(_lo,_hi,_v,_v,_v)

# State feedback during a narrow +y maneuver. Neither contacts nor
# speed estimates from the simulator are policy inputs. The output basis
# preserves the physical target midpoint and the history on the leg grid.
for _key,_lo,_hi,_default in [
   ('gain',0.,1.85,0.),('blend',0.,1.,.51),('cap',.16,1.86,1.04),
   ('swing',.0,1.43,1.),('balance',.0,1.43,1.),('lift',.0,1.43,1.),('hip',0.,1.34,1.),
   ('open',0.,1.43,1.),('late',.0,1.44,1.),('quiet',0.,1.,.04),
   ('level',0.,.9,.36),('width',.04,.78,.36),('watch',.0,1.,.24),
   ('min',.07,.84,.27),('span',.05,.76,.31),('safe',0.,1.,.36),
   ('exit',.12,1.,.74),('ramp',.026,.51,.21)]:
    CONFIG['stroke_'+_key]=(_lo,_hi,_default,_default,_default)

def contact_features(obs,proposal,scale):
    """Read only raw SDK measurements and the current lateral proposal."""
    base=hub_features(obs,proposal,scale)
    now=proposal[:,:12]*scale[:,:12]
    before=obs[:,41:53]*scale[:,:12]
    err=(before-obs[:,9:21])*33.
    rate=(now-before)*141.
    # Observed load history and camber. Wheel phases are represented
    # as an orthogonal pair, so there is no discontinuity at a wrap.
    u=obs[:,53:57]
    p,q,r,s=u.split(1,dim=1)
    c=p-q-r+s
    t=p+q-r-s
    mag=(c*c+t*t+.00000008).sqrt()
    c=c/mag;t=t/mag
    phi=torch.cat([c,t,c*t*2.,c*c-t*t],1)
    signed=obs[:,9:21:3]
    side=.25*(signed[:,:1]-signed[:,1:2]+signed[:,2:3]-signed[:,3:4])
    width=(side-.07)*21.
    return torch.cat([base,err,rate,signed*12.,width,phi,obs[:,:3]*32.],1).clamp(-5.,5.)

class ContactResponse(nn.Module):
    def __init__(self,prior):
        super().__init__()
        path=Path(prior).with_name('stroke539.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!='39220eb0d4311abdd4d56116b0f72fb44726289c98216f70b895505825974522':
            raise ValueError('Unexpected support response weights')
        with np.load(path,allow_pickle=False)as data:
            for k,v in data.items():
                self.register_buffer('w_'+k.replace('.','_'),torch.from_numpy(v))
    def forward(self,obs,action,scale,p,progress,active,risk,watch):
        before=contact_features(obs,action,scale)
        z=((before-self.w_mean)/self.w_scale).clamp(-4.,4.)
        h=torch.tanh(torch.nn.functional.linear(z,self.w_0_weight,self.w_0_bias))
        g=torch.tanh(torch.nn.functional.linear(h,self.w_2_weight,self.w_2_bias))
        net=torch.nn.functional.linear(g,self.w_4_weight,self.w_4_bias)
        request=1.62*torch.tanh(net[:,:16]/1.62)
        fast,soft=request.split(8,dim=1)
        y=fast+p['stroke_blend']*(soft-fast)
        preferred=torch.sigmoid(net[:,16:17])
        trust=smooth((preferred-p['stroke_level'])/p['stroke_width'])
        detect=smooth((watch-p['stroke_min'])/p['stroke_span'])
        adjust=trust+p['stroke_watch']*(detect-trust)
        apply=p['stroke_quiet']+(1.-p['stroke_quiet'])*adjust
        move=smooth((progress-p['stroke_exit'])/p['stroke_ramp'])
        step=p['stroke_open']+move*(p['stroke_late']-p['stroke_open'])
        weight=active*apply*step*p['stroke_gain']*(1.-p['stroke_safe']*risk)
        common=y[:,:1]*p['stroke_swing']
        twist=y[:,1:4]*p['stroke_balance']
        vertical=y[:,4:6]*p['stroke_lift']
        tilt=y[:,6:]*p['stroke_hip']
        demand=torch.cat([common,twist,vertical,tilt],1)*weight
        lim=p['stroke_cap']
        values=torch.minimum(lim,torch.maximum(-lim,demand))
        delta=torch.matmul(values,self.w_basis)
        unit=scale[:,:12]
        leg=action[:,:12]
        current=(leg-obs[:,41:53])*unit
        error=leg*unit-obs[:,9:21]
        # No increase in any rate or position excess. Keep the phase
        # history exactly; saturated proposals move toward the interval.
        above=torch.minimum((p['ratecap']-current).clamp_min(0.),(.073-error).clamp_min(0.))
        below=torch.minimum((p['ratecap']+current).clamp_min(0.),(.073+error).clamp_min(0.))
        period=32./LEG_GRID
        tick=unit*period
        k=torch.minimum((above.clamp_max(.0064)/tick).floor(),
                  torch.maximum(-(below.clamp_max(.0064)/tick).floor(),(delta/period).round()))
        altered=leg+k*period
        out=torch.cat([altered,action[:,12:]],1)
        return torch.where((active>0.)&(p['stroke_gain']>0.),out,action)
# Limit periodic correction if the measured heading error grows.
for _name,_a,_b,_default in [
    ('start',.007,.105,.023),('span',.01,.086,.041),
    ('fade',0.,1.,0.),('other',.0,1.5,1.),('speed',.0,.074,.0),
    ('tilt',.0,1.,0.),('rate',-.25,.25,0.),('yaw',-1.36,1.74,0.),
    ('wheel',-2.6,2.6,0.),('twist',-.074,.074,0.),('floor',.12,.81,.32),
    ('width',.061,.71,.314),('front',-.0014,.0018,0.),
    ('unload',0.,.61,0.),('threshold',.61,9.,3.94),('cap',.0005,.012,.0045),
    ('side',0.,1.24,0.),('rear',.0,1.14,0.),('release',.0,1.,0.)]:
    CONFIG['guide_'+_name]=(_a,_b,_default,_default,_default)
# Smooth support exchange during the first lateral steps. Coefficients
# are zero on import of any older policy. Units are rad and rad/s.
PRESS_KNOTS=28
PRESS_LIMIT={'abduct':.0044,'thigh':.0066,'bend':.0066,'rim':.082}
PRESS_START=len(CONFIG)
for _name,_limit in PRESS_LIMIT.items():
    for _i in range(PRESS_KNOTS):
        CONFIG['press_%s_%02d'%(_name,_i)]=(-_limit,_limit,0.,0.,0.)
PRESS_STOP=len(CONFIG)
CONFIG['press_risk']=(0.,1.,.87,.87,.87)
CONFIG['press_gain']=(0.,1.43,1.,1.,1.)
CONFIG['press_rough']=(0.,1.,.76,.76,.76)
# Adjust support only if both measured loading and the disturbance
# history suggest high lateral resistance. All parameters default off.
for _name,_lo,_hi,_start in [
    ('gain',0.,1.34,0.),('minimum',.091,.51,.154),('window',.07,.55,.185),
    ('floor',-.8,5.,1.9),('width',.55,6.2,2.75),('friction',0.,1.,.58),
    ('moment',-.19,.54,.17),('front',-.065,.123,0.),('knee',-.034,.096,0.),
    ('threshold',.2,6.,2.6),('limit',.001,.013,.006),
    ('hind',-.81,1.,.14),('opposite',-.93,1.,.1),('fade',0.,1.,.88),
    ('spread',-.013,.016,0.),('body',-.019,.019,0.),('load',-.13,.15,0.),
    ('diagonal',-.002,.002,0.),('lift',-.002,.003,0.),
    ('fore',-.0015,.0015,0.),('cycle',-.049,.055,0.)]:
    CONFIG['carryover_'+_name]=(_lo,_hi,_start,_start,_start)
# Average only proprioceptive abduction residuals. The filter is enabled
# independently of the earlier fast compensation to allow replay tests.
for _name,_lo,_hi,_base in [
   ('filter',0.,1.,0.),('rate',.014,.143,.042),('both',0.,1.,.58),
   ('center',1.55,4.79,2.93),('band',.39,2.71,1.17),
   ('quiet',.04,.56,.152),('hip',-.074,.089,0.),('heading',-.042,.046,0.),
   ('saturation',.11,1.,.63),('arm',-.008,.009,0.)]:
    CONFIG['surface_'+_name]=(_lo,_hi,_base,_base,_base)
# Transient movement at the change from broad support to the standard
# width. All biases vanish before and after the transition. Bounds in
# radians except for roll-rate compensation which is in seconds.
EXCHANGE_KNOTS=24
EXCHANGE_FIELDS=dict(shift=.015,twist=.011,spread=.009,roll=.012,
                     diagonal=.012,front=.012,heave=.01,rate=.044)
EXCHANGE_START=len(CONFIG)
for _name,_cap in EXCHANGE_FIELDS.items():
    for _i in range(EXCHANGE_KNOTS):
        CONFIG[f'exchange_{_name}_{_i:02d}']=(-_cap,_cap,0.,0.,0.)
EXCHANGE_END=len(CONFIG)
CONFIG['exchange_rough']=(0.,1.,.81,.81,.81)
CONFIG['exchange_bias']=(0.,1.33,1.,1.,1.)
def rims(obs,action,scale):
    a=contact_features(obs,action,scale)
    before=obs[:,41:53]*scale[:,:12]
    now=action[:,:12]*scale[:,:12]
    vel=obs[:,25:37]*20.
    force=80.*(before-obs[:,9:21])-2.*vel
    load=((-force[:,2::3]-.37)/2.4).clamp(0.,1.)
    target=action[:,12:16]*5.
    last=obs[:,53:57]*5.
    speed=obs[:,37:41]*20.
    rot=vel[:,1::3]+vel[:,2::3]
    shift=(now-before)*50.
    sag=shift[:,1::3]+shift[:,2::3]
    slip=(speed+rot)*2.3
    request=(target+sag)*2.3
    return torch.cat([a,load,force*.23,slip,request,(speed-last)*load*12.,
             (request-slip)*load,(speed-target)*load*13.,obs[:,3:5]*141.],1).clamp(-5.,5.)

class WheelAdjustment(nn.Module):
    def __init__(self,prior):
        super().__init__()
        file=Path(prior).with_name('rim574.npz')
        if hashlib.sha256(file.read_bytes()).hexdigest()!='62c146e2195b252bea6936e2ebafe1a9f157d78e0cec7fba71e7329a9e8a85e1':
            raise ValueError('Unexpected wheel residual weights')
        with np.load(file,allow_pickle=False)as data:
            for k,v in data.items():
                self.register_buffer('r_'+k.replace('.','_'),torch.from_numpy(v))
    def forward(self,obs,action,scale,p,side,stage,gate,risk,grade,shake,change):
        a=rims(obs,action,scale)
        u=((a-self.r_mean)/self.r_scale).clamp(-4.,4.)
        v=torch.tanh(torch.nn.functional.linear(u,self.r_0_weight,self.r_0_bias))
        u=torch.tanh(torch.nn.functional.linear(v,self.r_2_weight,self.r_2_bias))
        response=.10*torch.tanh(torch.nn.functional.linear(u,self.r_4_weight,self.r_4_bias)*.5)
        first,second=response.split(1,dim=1)
        move=first+p['rim_blend']*(second-first)
        # Suppress the adjustment in a large path correction or high tilt.
        # A second gain allows a different response at sustained load.
        ramp=smooth((stage-p['rim_wake'])/p['rim_width'])
        base=p['rim_start']+ramp*(p['rim_steady']-p['rim_start'])
        gain=base*gate*p['rim_gain']*(1.-p['rim_rough']*shake)
        gain=gain*(1.-p['rim_risk']*risk)*(1.-p['rim_steer']*change)
        coast=smooth((grade.abs()-p['rim_slack'])/.43)
        coast=coast+p['rim_mild']*(1.-coast)
        angle=smooth((obs[:,3:4].abs()-.0031)/.013)
        gain=gain*coast*(1.+p['rim_grade']*grade.abs()+p['rim_tilt']*angle).clamp(.0,1.76)
        # Opposite corrections on the left and right keep both Fourier
        # components and the previous steering estimate invariant.
        request=gain*move
        cap=p['rim_cap']
        c=p['x_center']
        old=action[:,12:16]
        delta=(5.*(old-obs[:,53:57])*side).mean(1,True)
        lower=(delta-.18).clamp_max(0.)*2./(1.+c)
        upper=(delta+.18).clamp_min(0.)*2./(1.+c)
        value=torch.minimum(upper,torch.maximum(lower,torch.minimum(cap,torch.maximum(-cap,request))))
        pair=old+.1*((1.-side)-(1.+side)*c)*value
        return torch.where((gain>0.)&(c>=0.)&(c<=.55),torch.cat([action[:,:12],pair],1),action)
# Wheel residual limits in rad/s. The response is disabled on all
# imported policies unless a newly fitted activation is specified.
for _name,_lo,_hi,_start in [
        ('gain',0.,1.3,0.),('blend',-.3,1.3,.54),
        ('start',0.,1.53,1.),('steady',0.,1.59,1.),
        ('wake',.0,.85,.42),('width',.028,.55,.36),
        ('cap',.007,.143,.071),('rough',0.,1.,.21),
        ('risk',0.,1.,.4),('grade',-.92,1.13,0.),('slack',0.,.55,.13),
        ('steer',0.,1.,.37),('tilt',-.92,1.46,0.),('mild',0.,1.,1.)]:
    CONFIG['rim_'+_name]=(_lo,_hi,_start,_start,_start)
# Slowly adapt wheel camber when the sustained lateral resistance is high.
# The same state is used for all four legs. Limit each displacement
# upstream of the inverse-dynamics, slew and servo constraints.
for _name,_lo,_hi,_base in [
        ('gate',0.,1.,0.),('entry',.2,.95,.46),('span',.10,.75,.37),
        ('pitch',-.02,.02,0.),('front',-.016,.034,0.),('rear',-.015,.033,0.),
        ('right',-.017,.029,0.),('other',-.017,.029,0.),
        ('bias',-.007,.007,0.),('sag',-.21,.17,0.),
        ('height',-.0033,.0033,0.),('support',-.16,.19,0.),
        ('rough',0.,1.,.13),('stop',.04,.68,.15),('free',0.,1.,.0)]:
    CONFIG['resist_'+_name]=(_lo,_hi,_base,_base,_base)
# Contact-dependent residual through late entry. Its progress gate is
# inactive while the initial pair is placed. Pressure is inferred only
# from the previous SDK action and joint encoders.
FINISH_KNOTS=20
FINISH_FIELDS=dict(slide=.013,spin=.008,wide=.008,roll=.008,
                  diagonal=.008,front=.008,heave=.008,velocity=.021)
FINISH_START=len(CONFIG)
for _name,_cap in FINISH_FIELDS.items():
    for _i in range(FINISH_KNOTS):
        CONFIG[f'finish_{_name}_{_i:02d}']=(-_cap,_cap,0.,0.,0.)
FINISH_END=len(CONFIG)
for _name,_lo,_hi,_base in [
        ('gain',0.,1.35,1.),('onset',.12,.97,.747),('ramp',.035,.52,.091),
        ('level',-.75,6.5,3.28),('width',.55,3.85,1.64),
        ('flat',0.,1.,0.),('watch',0.,1.,.81),('rough',0.,1.,.79)]:
    CONFIG['finish_'+_name]=(_lo,_hi,_base,_base,_base)

# Free-stride corrections are independent of the pressure response
# learned at the end of stance entry. Zero rows reproduce that gait.
STRIDE_START=len(CONFIG)
for _name,_cap in FINISH_FIELDS.items():
    for _i in range(FINISH_KNOTS):
        CONFIG[f'stride_{_name}_{_i:02d}']=(-_cap,_cap,0.,0.,0.)
STRIDE_END=len(CONFIG)
for _name,_lo,_hi,_base in [
        ('gain',0.,1.35,1.),('onset',.73,.98,.946),('ramp',.023,.46,.054),
        ('avoid',0.,1.,.72),('watch',0.,1.,.84),('rough',0.,1.,.86)]:
    CONFIG['stride_'+_name]=(_lo,_hi,_base,_base,_base)


# Fore/aft placement at constant lateral speed. Every coefficient defaults
# to zero. Preserve the leg servo and rate limits after summing the
# corrections. The yaw and position estimates use the existing commands.
FORESTEP_START=len(CONFIG)
FORESTEP_FIELDS=dict(shift=.013,lead=.013,hand=.013,cross=.013,
                    stance=.012,carry=.012,rock=.012,spring=.012)
for _name,_cap in FORESTEP_FIELDS.items():
    for _i in range(FINISH_KNOTS):
        CONFIG[f'forestep_{_name}_{_i:02d}']=(-_cap,_cap,0.,0.,0.)
FORESTEP_END=len(CONFIG)
for _name,_lo,_hi,_base in [
        ('gain',0.,1.24,1.),('onset',.13,.99,.938),('ramp',.04,.44,.062),
        ('avoid',0.,1.,.49),('watch',0.,1.,.91),('rough',0.,1.,.9)]:
    CONFIG['forestep_'+_name]=(_lo,_hi,_base,_base,_base)


# A separate short-stroke response for strong lateral tire resistance.
# It is driven by the observations and previous actions only.
TRACTION_START=len(CONFIG)
for _name,_cap in FINISH_FIELDS.items():
    for _i in range(FINISH_KNOTS):
        CONFIG[f'traction_{_name}_{_i:02d}']=(-_cap,_cap,0.,0.,0.)
TRACTION_END=len(CONFIG)
for _name,_lo,_hi,_base in [
        ('gain',0.,1.25,1.),('onset',.52,.99,.836),('ramp',.039,.21,.096),
        ('load',2.,5.4,2.645),('span',.35,2.45,.995),
        ('motion',.19,.83,.333),('window',.036,.48,.173),
        ('quiet',0.,1.,0.),('tilt',0.,1.,.47)]:
    CONFIG['traction_'+_name]=(_lo,_hi,_base,_base,_base)


# A brief impact on firm ground and sustained resistance both move
# the IMU. Preserve part of the smooth cyclic response during isolated
# impacts, while allowing a different transfer under continuing load.
STABILITY_START=len(CONFIG)
for _name,_lo,_hi,_base in [
        ('gain',0.,1.,0.),('load',1.6,4.8,2.24),('span',.28,2.4,1.03),
        ('onset',.52,.99,.69),('rise',.047,.27,.115),
        ('angle',0.,1.,.21),('floor',.13,.53,.328),('width',.052,.41,.14),
        ('cycle',0.,1.,.51),('period',0.,1.,.51),
        ('turn',0.,1.,.87),('soft',0.,1.32,.61),('strong',.36,1.42,1.),
        ('keep',0.,1.,.97),('flow',0.,1.,1.),('guide',0.,1.,1.)]:
    CONFIG['stability_'+_name]=(_lo,_hi,_base,_base,_base)


# Bounded short-horizon corrections from the existing 57 SDK channels.
# The forecaster observes the full, unmodified previous motor command.
# Predict a disturbance first. Each gain below acts on one normalized,
# clipped observation. All gains and the overall strength default to zero.
FORECAST_SIGNALS=("instant","soon","sustained","rollout","spin",
                  "bank","pitch","late","turn","coast",
                  "cross","shift","contrast","wave","deficit","excess")
FORECAST_MODES=("slide","steer","wide","roll","diag","front","heave","lead","fore","hand")
FORECAST_START=len(CONFIG)
for _mode in FORECAST_MODES:
    for _item in FORECAST_SIGNALS:
        CONFIG['sense_'+_mode+'_'+_item]=(-.008,.008,0.,0.,0.)
FORECAST_END=len(CONFIG)
for _name,_lo,_hi,_base in [
        ('gain',0.,1.1,0.),('onset',.57,.99,.846),('rise',.03,.32,.107),
        ('floor',.15,.65,.346),('width',.04,.44,.17),('quiet',0.,1.,0.),
        ('limit',.0008,.012,.006),('angle',0.,1.,.76),
        ('sustain',0.,1.,.35),('need',.38,1.68,.89),('ramp',.12,1.32,.5)]:
    CONFIG['sense_'+_name]=(_lo,_hi,_base,_base,_base)

def predictor_inputs(obs):
    """Only the observation the SDK already delivers at this control tick."""
    wheels=obs[:,53:57]
    fl,fr,hl,hr=wheels.split(1,dim=1)
    c=fl-fr-hl+hr
    s=fl+fr-hl-hr
    r=(c*c+s*s+1.e-10).sqrt()
    c,s=c/r,s/r
    a,b=c*c-s*s,2.*c*s
    phase=torch.cat([c,s,a,b,c*a-s*b,c*b+s*a,a*a-b*b,2.*a*b],1)
    # The pressure estimate uses the same positive torque sign as the
    # raw SDK. No coordinates from the simulator are required here.
    old=obs[:,41:53].reshape(-1,4,3)
    goal=torch.cat([old[:,:,:1]*.125,old[:,:,1:]*.25],dim=2).reshape(-1,12)
    gap=goal-obs[:,9:21]
    load=80.*gap-40.*obs[:,25:37]
    return torch.cat([obs[:,:5],obs[:,7:8],obs[:,9:21],obs[:,25:41],
                      gap,wheels,load.abs(),phase],dim=1)

class MotionForecast(nn.Module):
    def __init__(self,prior,entry=False):
        super().__init__()
        paths=('forecast751.npz','forecast774.npz')
        expected=('bce6f726222900714d0e420ea88a783ab50e4d7ad7ded0b3f1bd60226597bbc5',
                  'ffda079f68167ca825e09db5972e7250a80361d1e1ee1c2fc7a1ed601c2b16b0')
        path=Path(prior).with_name(paths[int(entry)])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected[int(entry)]:
            raise ValueError('Incorrect proprioceptive forecast')
        with np.load(path,allow_pickle=False)as data:
            for k,v in data.items():
                self.register_buffer('w_'+k.replace('.','_'),torch.from_numpy(v))
    def forward(self,obs):
        values=predictor_inputs(obs)
        z=((values-self.w_mean)/self.w_scale).clamp(-4.,4.)
        h=torch.tanh(torch.nn.functional.linear(z,self.w_0_weight,self.w_0_bias))
        g=torch.tanh(torch.nn.functional.linear(h,self.w_2_weight,self.w_2_bias))
        return torch.nn.functional.linear(g,self.w_4_weight,self.w_4_bias)*self.w_unit

# The first pair of support exchanges can precede the confidence
# interval of the short-horizon forecast. Smooth local leg corrections
# use the existing disturbance history and sensed orientation rates.
ACQUIRE_KNOTS=19
ACQUIRE_MODES=("slide","steer","wide","roll","diag","front","heave","lead","fore","hand")
ACQUIRE_START=len(CONFIG)
for _name in ACQUIRE_MODES:
    for _idx in range(ACQUIRE_KNOTS):
        CONFIG[f'acquire_{_name}_{_idx:02d}']=(-.015,.015,0.,0.,0.)
ACQUIRE_TRACK=len(CONFIG)
ACQUIRE_SIGNALS=("roll","pitch","wx","wy","wz","falloff","gait_x","gait_y")
for _name in ACQUIRE_MODES:
    for _item in ACQUIRE_SIGNALS:
        CONFIG['acquire_'+_name+'_'+_item]=(-.005,.005,0.,0.,0.)
ACQUIRE_END=len(CONFIG)
for _name,_lo,_hi,_val in [
        ('gain',0.,1.,0.),('start',.095,.61,.165),
        ('edge',.04,.23,.081),('fade',.06,.41,.164),
        ('early',.38,.72,.525),('mid',.26,.66,.467),
        ('late',.22,.56,.368),('width',.037,.42,.147),
        ('limit',.00065,.013,.0072),
        ('feedback',0.,1.,.72)]:
    if 'acquire_'+_name in CONFIG:raise ValueError('duplicate '+_name)
    CONFIG['acquire_'+_name]=(_lo,_hi,_val,_val,_val)


# Early predictions are calibrated separately from steady support.
# The decoder consumes the same single SDK observation at every tick.
EARLY_FIELDS=('instant','soon','sustained','forward','turn','roll','pitch','late',
              'spin','coast','need','extra','yaw_cross','roll_cross','sin','cos',
              'second','doubling','weight','light')
EARLY_START=len(CONFIG)
for _mode in FORECAST_MODES:
    for _item in EARLY_FIELDS:
        _field='early_estimate_'+_mode+'_'+_item
        if _field in CONFIG:raise ValueError('duplicate '+_field)
        CONFIG[_field]=(-.0065,.0065,0.,0.,0.)
EARLY_END=len(CONFIG)
for _key,_a,_b,_t in [
        ('acquire_slope',0.,1.,0.),('tip_active',0.,1.,0.),
        ('tip_start',.095,.63,.184),('tip_edge',.04,.29,.090),
        ('tip_end',.63,1.18,1.),('tip_fade',.048,.29,.147),
        ('tip_floor',.22,.74,.471),('tip_late',.18,.61,.327),
        ('tip_blend',.033,.39,.131),('tip_wake',.05,.96,.42),
        ('tip_request',0.,1.,.64),('tip_slope',0.,1.,.56),
        ('tip_cap',.00038,.0098,.0067),('tip_extra',0.,1.,0.)]:
    if _key in CONFIG:raise ValueError('duplicate '+_key)
    CONFIG[_key]=(_a,_b,_t,_t,_t)

# Smooth corrections on the first supporting diagonal only. Indices
# come from the same lateral entry phase that drives the previous gait.
TRANSFER_KNOTS=16
TRANSFER_FIELDS=('flx','fly','flk','frx','fry','frk','hlx','hly','hlk','hrx','hry','hrk')
TRANSFER_BEGIN=len(CONFIG)
for _field in TRANSFER_FIELDS:
    for _i in range(TRANSFER_KNOTS):
        _label='place_'+_field+'_%02d'%_i
        if _label in CONFIG:raise ValueError(_label)
        _radius=.009 if _field[-1]=='k' else .0075
        CONFIG[_label]=(-_radius,_radius,0.,0.,0.)
TRANSFER_END=len(CONFIG)
for _label,_default in [('place_rough',.81),('place_risk',.76),('place_noise',.42),('place_gain',1.)]:
    if _label in CONFIG:raise ValueError(_label)
    CONFIG[_label]=(0.,1.,_default,_default,_default)

# Action-conditioned response measured with perturbations in simulation.
# The sensor inputs, proposed target and gate are all from this cycle.
RESULT_START=len(CONFIG)
for _name,_lo,_hi,_val in [
        ('gain',0.,2.6,0.),('slide',0.,1.4,1.),('flex',0.,1.4,1.),
        ('twist',0.,1.4,1.),('focus',0.,1.,0.),('width',.052,.36,.153),
        ('floor',.385,.85,.5),('entry',.0,1.43,1.),('first',.38,.86,.5),
        ('lead',.0,.8,0.),('knee',.18,1.25,1.),('bias',-.12,.29,.073)]:
    if 'result_'+_name in CONFIG:raise ValueError(_name)
    CONFIG['result_'+_name]=(_lo,_hi,_val,_val,_val)

class ImpulseResponse(nn.Module):
    def __init__(self,prior):
        super().__init__()
        file=Path(prior).with_name('response805.npz')
        if hashlib.sha256(file.read_bytes()).hexdigest()!='302e8a3b501c80418f81b84017e2f5a041e5cda50a8841dc4d2df29a70118b5d':
            raise ValueError('Incorrect action response model')
        with np.load(file,allow_pickle=False)as data:
            for key,v in data.items():
                self.register_buffer('r_'+key.replace('.','_'),torch.from_numpy(v))
        # Signed excitation directions in whole increments of 1/1024.
        f=torch.tensor([1.,1.,-1.,-1.])
        s=torch.tensor([1.,-1.,1.,-1.])
        z=f*0.
        basis=[]
        for axis,k in ((f*f,13.),(f,8.),(s,8.)):
            basis.append(torch.stack([k*axis,z,z],dim=1).flatten())
        for axis,k in ((s,6.),(f*s,6.),(f,4.),(f*f,4.)):
            bend=axis*f*k
            basis.append(torch.stack([z,-.5*bend,bend],dim=1).flatten())
        self.register_buffer('response_basis',torch.stack(basis))
        self.register_buffer('limits',torch.tensor([[29.,11.,17.]*4]))
        self.register_buffer('bend_only',torch.tensor([[0.,0.,1.]*4]))
    def forward(self,obs,proposed,confidence,p):
        last=obs[:,41:53]
        delta=proposed[:,:12]-last
        wheel=proposed[:,12:16]-obs[:,53:57]
        sensor=predictor_inputs(obs)
        features=torch.cat([sensor,delta,delta.abs(),wheel,confidence],1)
        z=((features-self.r_mean)/self.r_scale).clamp(-4.,4.)
        x=torch.tanh(torch.nn.functional.linear(z,self.r_0_weight,self.r_0_bias))
        h=torch.tanh(torch.nn.functional.linear(x,self.r_2_weight,self.r_2_bias))
        out=torch.nn.functional.linear(h,self.r_4_weight,self.r_4_bias)
        act=torch.tanh(out[:,:7])
        urge=((-out[:,7:8]*.49-out[:,8:9]*.51-p['result_bias'])/.62).clamp(0.,1.)
        focus=1.-p['result_focus']*(1.-urge)
        coefficients=torch.cat([act[:,:1]*p['result_slide'],act[:,1:3]*p['result_twist'],
                                act[:,3:7]*p['result_flex']],1)
        q=torch.matmul(coefficients,self.response_basis)
        q=q*(1.+self.bend_only*(p['result_knee']-1.))
        return q*focus


EFFORT_START=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('gain',0.,2.85,0.),('pair',0.,1.45,1.),('hip',0.,1.45,.5),
        ('thigh',0.,1.45,.5),('knee',0.,1.45,.5),('wide',0.,1.45,.16),
        ('urgent',0.,1.,0.),('need',.21,1.3,.62),('threshold',.045,.71,.385),
        ('fade',.062,.33,.104),('ramp',.0,1.35,1.),('rough',0.,1.,.0),
        ('guide',0.,1.,.0),('fit',0.,1.4,0.),('settled',0.,1.4,1.)]:
    if 'effort_'+_name in CONFIG:raise ValueError(_name)
    CONFIG['effort_'+_name]=(_lo,_hi,_v,_v,_v)
EFFORT_FIELDS=('drive','abduct','pitch','bend','rear','opposite','support')
EFFORT_KNOTS=33
EFFORT_INITIAL=len(CONFIG)
for _prefix,_knots in (('lift',EFFORT_KNOTS),('tread',FINISH_KNOTS)):
    for _field in EFFORT_FIELDS:
        for _j in range(_knots):
            _key='effort_'+_prefix+'_'+_field+'_'+str(_j).zfill(2)
            if _key in CONFIG:raise ValueError(_key)
            CONFIG[_key]=(-1.4,1.4,0.,0.,0.)
EFFORT_CYCLE=EFFORT_INITIAL+len(EFFORT_FIELDS)*EFFORT_KNOTS
EFFORT_END=len(CONFIG)

def effort_inputs(obs,act,watch):
    # Training and the deployed graph share this function verbatim.
    scale=torch.tensor([[.125,.25,.25]*4],device=obs.device,dtype=obs.dtype)
    x=obs[:,9:21]
    v=obs[:,25:37]*20.
    wheel=obs[:,37:41]*20.
    last=obs[:,41:53]*scale
    pos=act[:,:12]*scale
    w=act[:,12:16]*5.
    prev=obs[:,53:57]*5.
    rate=w-prev
    step=(pos-last)*50.
    tau=80.*(last-x)-2.*v
    next_tau=80.*(pos-x)-2.*v
    roll=(wheel+v[:,1::3]+v[:,2::3])
    aim=w+step[:,1::3]+step[:,2::3]
    load=((-tau[:,5:6]-.59)/3.8).clamp(0.,1.)
    gap=w-wheel
    vrel=v-step
    local=torch.cat((gap[:,1:2],rate[:,1:2],aim[:,1:2],roll[:,1:2],
           vrel[:,3:6],v[:,3:6],next_tau[:,3:6],tau[:,3:6],wheel[:,1:2]),dim=1)
    return torch.cat((obs[:,:5],watch,x,v,wheel,prev,tau,next_tau,step,w,rate,
        vrel,gap,roll,aim,aim-roll,load,local*load,local*rate[:,1:2],
        20.*(gap-rate),vrel.abs(),gap.abs()),dim=1)

class SupportEffort(nn.Module):
    """Predict a small adjustment from encoders and the proposed target."""
    def __init__(self,prior):
        super().__init__()
        file=Path(prior).with_name('effort837.npz')
        if hashlib.sha256(file.read_bytes()).hexdigest()!='7c43a322ba87c83bd8ea8409490553093e3407bcb3e5b6127e1294079f7f1180':
            raise ValueError('Incorrect support effort weights')
        with np.load(file,allow_pickle=False)as data:
            for key,v in data.items():
                self.register_buffer('e_'+key.replace('.','_'),torch.from_numpy(v))
        b=torch.zeros(7,13)
        b[0,12]=.021
        b[1,3]=8.
        b[2,4]=5.
        b[3,5]=5.
        b[4,10:12]=torch.tensor([3.,-5.])
        b[5,[0,6,9]]=6.
        b[6,[1,2,7,8]]=torch.tensor([-2.,4.,2.,-4.])
        self.register_buffer('effort_basis',b)
        self.register_buffer('limits',torch.tensor([[13.,8.,8.]*4]))

    def forward(self,obs,proposed,score,p):
        z=((effort_inputs(obs,proposed,score)-self.e_mean)/self.e_scale).clamp(-4.,4.)
        x=torch.tanh(torch.nn.functional.linear(z,self.e_0_weight,self.e_0_bias))
        h=torch.tanh(torch.nn.functional.linear(x,self.e_2_weight,self.e_2_bias))
        out=torch.nn.functional.linear(h,self.e_4_weight,self.e_4_bias)
        need=((out[:,7:8]*.63+out[:,8:9]*.37+p['effort_need'])/.89).clamp(0.,1.)
        boost=1.-p['effort_urgent']*(1.-need)
        coef=torch.cat([p['effort_'+k]for k in ('pair','hip','thigh','knee','wide','wide','wide')],1)
        return torch.tanh(out[:,:7])*coef*boost

    def apply_trim(self,obs,proposed,units,side,p,effort):
        # Move the legs in integer steps so that the observer, phase
        # and angle bits survive unchanged. Limit setpoint rate and error.
        delta=torch.matmul(effort,self.effort_basis)
        q=proposed[:,:12]
        last=(q-obs[:,41:53])*units
        err=q*units-obs[:,9:21]
        more=torch.minimum((p['ratecap']-last).clamp_min(0.),(.073-err).clamp_min(0.))
        less=torch.minimum((p['ratecap']+last).clamp_min(0.),(.073+err).clamp_min(0.))
        requested=torch.minimum(self.limits,torch.maximum(-self.limits,delta[:,:12]))
        quantum=units*(64./LEG_GRID)
        ticks=torch.maximum(-(less/quantum).floor(),torch.minimum((more/quantum).floor(),requested.round()))
        adjusted=q+ticks*(64./LEG_GRID)
        # Each pair moves together. Keep the weighted wheel mean and
        # yaw-rate margin from the previous steering controller.
        c=p['x_center']
        w=proposed[:,12:16]
        diff=(5.*(w-obs[:,53:57])*side).mean(1,True)
        lower=(diff-.18).clamp_max(0.)*2./(1.+c)
        upper=(diff+.18).clamp_min(0.)*2./(1.+c)
        increment=torch.maximum(lower,torch.minimum(upper,delta[:,12:13].clamp(-.039,.039)))
        right=w+.1*((1.-side)-(1.+side)*c)*increment
        return torch.cat((adjusted,right),1)


# During the first lateral steps the distance between the wheels can
# still differ after two otherwise identical standing commands. Measure
# the mean spread with opposite signs for left and right encoders.
WIDTH_START=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('gain',0.,1.15,0.),('start',-.043,.009,-.017),
        ('range',.096,.21,.161),('band',.0075,.042,.014),
        ('stop',.64,1.,.983),('fade',.109,.45,.186),
        ('watch',.15,.69,.385),('soft',.071,.39,.135),
        ('low',0.,1.,.0),('tilt',0.,1.,.55)]:
    if 'spread_'+_name in CONFIG:raise ValueError(_name)
    CONFIG['spread_'+_name]=(_lo,_hi,_v,_v,_v)
WIDTH_FIELDS=('slide','yaw','open','cross','bend','roll','pair','lean','lead','shear','sway')
WIDTH_INITIAL=len(CONFIG)
for _kind in ('entry','stance'):
    for _field in WIDTH_FIELDS:
        for _j in range(EFFORT_KNOTS):
            _key='spread_'+_kind+'_'+_field+'_'+str(_j).zfill(2)
            if _key in CONFIG:raise ValueError(_key)
            CONFIG[_key]=(-1.6,1.6,0.,0.,0.)
WIDTH_MIDDLE=WIDTH_INITIAL+len(WIDTH_FIELDS)*EFFORT_KNOTS
WIDTH_END=len(CONFIG)


# Compensate periodic residuals at the command after support response.
# The table is cyclic and shares the gait clock. Default zero control
# reproduces the same stance and wheel commands.
POSTSTEP_START=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('gain',0.,1.17,0.),('begin',.64,.97,.925),('fade',.045,.25,.074),
        ('quiet',.15,.7,.37),('rolloff',.07,.43,.143),('rough',0.,1.,0.),
        ('tilt',0.,1.,.73),('loaded',0.,1.,.12)]:
    if 'poststep_'+_name in CONFIG:raise ValueError(_name)
    CONFIG['poststep_'+_name]=(_lo,_hi,_v,_v,_v)
POSTSTEP_INITIAL=len(CONFIG)
for _field in WIDTH_FIELDS:
    for _j in range(FINISH_KNOTS):
        _key='poststep_'+_field+'_'+str(_j).zfill(2)
        if _key in CONFIG:raise ValueError(_key)
        CONFIG[_key]=(-1.55,1.55,0.,0.,0.)
POSTSTEP_END=len(CONFIG)

# Adapt the opening stride to encoder-derived stance width. The width
# term is measured before applying either change. All new gains default
# to zero. An empty table leaves the nominal sequence intact.
STEPIN_START=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('gain',0.,1.16,0.),('center',-.045,.0,-.017),
        ('range',.092,.207,.167),('band',.006,.042,.013),
        ('shape',-.027,.03,0.),('watch',0.,1.,.91),
        ('limit',.57,1.,.94),('ramp',.052,.29,.16),
        ('tilt',0.,1.,.73),('head',0.,1.,.51)]:
    if 'stepin_'+_name in CONFIG:raise ValueError(_name)
    CONFIG['stepin_'+_name]=(_lo,_hi,_v,_v,_v)
STEPIN_FIELDS=('side','glide','steer','open','swing','lift','extend','load','yaw')
STEPIN_INITIAL=len(CONFIG)
for _block in ('base','width'):
    for _field in STEPIN_FIELDS:
        for _j in range(LAT_GRID+1):
            _name='stepin_'+_block+'_'+_field+'_'+str(_j).zfill(2)
            if _name in CONFIG:raise ValueError(_name)
            CONFIG[_name]=(-1.44,1.44,0.,0.,0.)
STEPIN_MIDDLE=STEPIN_INITIAL+len(STEPIN_FIELDS)*(LAT_GRID+1)
STEPIN_END=len(CONFIG)

# A single correction of ten coordinated leg motions, trained on
# independent impulse responses from the two command speeds.
CONTACT_START=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('gain',0.,2.73,.0),('level',.25,.83,.467),('fade',.054,.34,.119),
        ('slide',.0,1.43,1.),('flex',.0,1.39,1.),('twist',.0,1.44,1.),
        ('cross',.0,1.32,1.),('fore',.0,1.29,1.),('urgent',.0,1.,.81),
        ('risk',.0,1.,0.),('heading',.0,1.,0.),('shake',.0,1.,0.),
        ('steady',.0,1.41,1.),('delay',.0,.43,.0),('offset',-.25,.38,.079)]:
    if 'contact860_'+_name in CONFIG:raise ValueError(_name)
    CONFIG['contact860_'+_name]=(_lo,_hi,_v,_v,_v)

def contact_inputs(obs,act,watch):
    # No phase clock or velocity estimator from the simulator. Reconstruct
    # nominal motor errors using the raw SDK action convention only.
    state=predictor_inputs(obs)
    rate=obs[:,25:37]*20.
    scale=torch.tensor([[.125,.25,.25]*4],device=obs.device,dtype=obs.dtype)
    early=obs[:,41:53]*scale
    goal=act[:,:12]*scale
    dq=(goal-early)*50.
    w=act[:,12:]*5.
    prev=obs[:,53:57]*5.
    rim=obs[:,37:41]*20.
    tau=(goal-obs[:,9:21])*80.-2.*rate
    late=(early-obs[:,9:21])*80.-2.*rate
    trim=w-prev
    load=late[:,2::3]*torch.tensor([[-1.,-1.,1.,1.]],device=obs.device,dtype=obs.dtype)
    contact=((load-.18)/2.95).clamp(0.,1.)
    support=(tau[:,::3]-late[:,::3])*contact
    delta=rate-dq
    slip=rim+rate[:,1::3]+rate[:,2::3]
    spin=w+dq[:,1::3]+dq[:,2::3]
    return torch.cat([state,dq,dq.abs(),tau,late,delta,trim,slip,spin,watch,
            spin-slip,support,contact,contact*delta[:,::3],contact*slip,
            contact*tau[:,::3],(1.-contact)*dq[:,::3],delta.abs()],1)
class ContactCorrection(nn.Module):
    """Use the previous SDK action and the current controller proposal."""
    def __init__(self,prior,stage=860):
        super().__init__()
        if stage not in (860,948):raise ValueError('unknown contact dynamics')
        self.prefix='contact'+str(stage)+'_'
        file=Path(prior).with_name('correction'+str(stage)+'.npz')
        required={860:'6a37370f56b2b81e6f95f3c42819b113dea221004d27349dee8ec2fae7627b21',948:'b9e78ff5a7f00ce696323fb9fd70234d4217741af39711db94cd83733e8bb1be'}
        if hashlib.sha256(file.read_bytes()).hexdigest()!=required[stage]:
            raise ValueError('Incorrect contact correction weights')
        with np.load(file,allow_pickle=False)as data:
            for key,v in data.items():
                self.register_buffer('w_'+key.replace('.','_'),torch.from_numpy(v))
        front=torch.tensor([1.,1.,-1.,-1.])
        side=torch.tensor([1.,-1.,1.,-1.])
        both=front*side
        zero=torch.zeros(4)
        axis_units=torch.ones(4)
        basis=[]
        for a,size in [(axis_units,13.),(front,8.),(side,8.)]:
            basis.append(torch.stack([a*size,zero,zero],1).flatten())
        for mode,size in [(side,6.),(both,6.),(front,4.),(axis_units,4.)]:
            knee=mode*front*size
            basis.append(torch.stack([zero,-.5*knee,knee],1).flatten())
        basis.append(torch.stack([both*8.,zero,zero],1).flatten())
        basis.append(torch.stack([zero,axis_units*4.,zero],1).flatten())
        basis.append(torch.stack([zero,side*4.,zero],1).flatten())
        self.register_buffer('leg_basis',torch.stack(basis))
        self.register_buffer('bounds',torch.tensor([[29.,11.,17.]*4]))

    def forward(self,obs,act,watch,p,permission,units):
        features=contact_inputs(obs,act,watch)
        z=((features-self.w_mean)/self.w_scale).clamp(-4.,4.)
        h=torch.tanh(torch.nn.functional.linear(z,self.w_0_weight,self.w_0_bias))
        h=torch.tanh(torch.nn.functional.linear(h,self.w_2_weight,self.w_2_bias))
        out=torch.nn.functional.linear(h,self.w_4_weight,self.w_4_bias)
        need=((-out[:,10:11]*.53-out[:,11:12]*.47+p[self.prefix+'offset'])/.78).clamp(0.,1.)
        reach=permission*(1.-p[self.prefix+'urgent']*(1.-need))
        weights=torch.cat([p[self.prefix+key]for key in
            ('slide','twist','twist','flex','flex','flex','flex','cross','fore','fore')],1)
        delta=torch.matmul(torch.tanh(out[:,:10])*weights,self.leg_basis)*reach
        delta=torch.maximum(-self.bounds,torch.minimum(self.bounds,delta))
        # Keep the wheel targets and lower state digits bit for bit.
        # Preserve any tighter slew and deflection margins.
        q=act[:,:12]
        last=(q-obs[:,41:53])*units
        err=q*units-obs[:,9:21]
        quantum=units*(64./LEG_GRID)
        up=torch.minimum((p['ratecap']-last).clamp_min(0.),(.073-err).clamp_min(0.))
        dn=torch.minimum((p['ratecap']+last).clamp_min(0.),(.073+err).clamp_min(0.))
        ticks=torch.maximum(-(dn/quantum).floor(),torch.minimum((up/quantum).floor(),delta.round()))
        legs=torch.where(permission>0.,q+ticks*(64./LEG_GRID),q)
        return torch.cat([legs,act[:,12:16]],1)


# Warm starts from a measured narrow stance. The previous lateral entry
# clock used an inactive phase for a stopped robot, which reset the entire
# stance progression even when the hips were already compact.
RESUME_START=len(CONFIG)
for prefix in ('still','driving'):
    for suffix,(lo,hi,val)in dict(enable=(0.,1.,0.),phase=(-.5,.5,.0),time=(.32,1.,.94),
        adjust=(-4.,4.,0.),bias=(-.035,.035,0.),turn=(-.16,.16,0.),trust=(.0,1.,.5),
        retain=(-.5,.5,0.),speed=(-.038,.038,0.)).items():
        CONFIG['resume_'+prefix+'_'+suffix]=(lo,hi,val,val,val)
for suffix,(lo,hi,val)in dict(gain=(0.,1.,0.),limit=(0.,.055,.012),
        shared=(0.,1.,1.),lower=(.01,.056,.014),span=(.025,.092,.057),
        opening=(.001,.015,.006),fade=(.0,.95,.0),rate=(-2.,4.,0.)).items():
    CONFIG['relief_'+suffix]=(lo,hi,val,val,val)

ROLL_RELIEF_START=len(CONFIG)
for suffix,(lo,hi,val)in dict(beta=(0.,.92,0.),approach=(0.,.91,0.),
        target=(.607,.707,.642),cap=(.025,.17,.15)).items():
    CONFIG['rim_relief_'+suffix]=(lo,hi,val,val,val)

# The second regressor was fitted on new closed-loop perturbations
# after the earlier contact model had formed its bounded leg command.
CONTACT948_START=len(CONFIG)
for _name in tuple(CONFIG):
    if _name.startswith('contact860_'):
        CONFIG[_name.replace('contact860_','contact948_')]=CONFIG[_name]

# Longitudinal and differential wheel compensation during the stance
# change. Both directions are orthogonal to the two gait phase carriers.
RIM_ENTRY_START=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('gain',0.,1.45,0.),('steer',0.,1.49,1.),('width',-.055,.055,.0),
        ('cap',.035,.17,.115),('begin',.009,.105,.036),('fade',.051,.29,.126),
        ('watch',.21,.69,.46),('rolloff',.057,.39,.182),('minimum',0.,1.,.22),
        ('risk',0.,1.,.54),('shake',0.,1.,.23),('guide',0.,1.,.29),
        ('unload',.0,.41,.0),('load_cap',.03,.18,.09),('couple',.0,1.,.66)]:
    _key='rim_entry_'+_name
    if _key in CONFIG:raise ValueError(_key)
    CONFIG[_key]=(_lo,_hi,_v,_v,_v)
RIM_ENTRY_INITIAL=len(CONFIG)
for _field in ('roll','turn'):
    for _j in range(EFFORT_KNOTS):
        _key='rim_entry_'+_field+'_'+str(_j).zfill(2)
        if _key in CONFIG:raise ValueError(_key)
        CONFIG[_key]=(-.186,.186,.0,.0,.0)
RIM_ENTRY_END=len(CONFIG)

# Optional support widening when the projected gravity vector shifts
# toward +y. Tick counts retain all low-order action state fields.
BANK_A16=len(CONFIG)
for _suffix,_lo,_hi,_v in [
        ('enable',0.,1.,0.), ('hip',-80.,80.,0.), ('knee',-32.,32.,0.),
        ('wide',-48.,238.,0.), ('low',-32.,32.,0.), ('turn',-48.,48.,0.),
        ('fore',-48.,48.,0.), ('start',.002,.068,.019), ('span',.007,.085,.019),
        ('rate',-.053,.129,.031), ('minimum',.08,.95,.55), ('fade',.04,.55,.17)]:
    _key='balance_guard_'+_suffix
    if _key in CONFIG:raise ValueError(_key)
    CONFIG[_key]=(_lo,_hi,_v,_v,_v)
BANK_A16_END=len(CONFIG)

# Feed-forward estimates are made from SDK data after the existing
# stance corrections. Zero gain keeps earlier policies unchanged.
CATCH_BEGIN=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('gain',0.,2.5,0.),('threshold',.075,.75,.24),('span',.045,.31,.119),
        ('short',0.,1.,1.),('onset',0.,1.,1.),('cover',0.,1.,0.),
        ('urgency',0.,1.,0.),('horizon',.1,5.,2.81),('dip',-2.,4.,1.24),
        ('gate',.18,.62,.345),('opening',-3.,3.,.47),('spike',.1,9.,3.05),
        ('align',0.,1.,1.),('side',0.,1.4,1.),('transfer',0.,1.36,1.),
        ('stable',0.,1.,0.),('lag',.28,.94,.61)]:
    _attr='catch_'+_name
    if _attr in CONFIG:raise ValueError(_attr)
    CONFIG[_attr]=(_lo,_hi,_v,_v,_v)
CATCH_END=len(CONFIG)

class ContactForecast(nn.Module):
    """Short-horizon support and motion forecasts without extra sensors."""
    def __init__(self,prior,name,digest):
        super().__init__()
        file=Path(prior).with_name(name+'.npz')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError('Incorrect contact weights '+name)
        with np.load(file,allow_pickle=False)as data:
            for key,v in data.items():
                self.register_buffer('w_'+key.replace('.','_'),torch.from_numpy(v))

    def forward(self,x):
        z=((x-self.w_mean)/self.w_scale).clamp(-4.,4.)
        h=torch.tanh(torch.nn.functional.linear(z,self.w_0_weight,self.w_0_bias))
        h=torch.tanh(torch.nn.functional.linear(h,self.w_2_weight,self.w_2_bias))
        return torch.nn.functional.linear(h,self.w_4_weight,self.w_4_bias)

class ContactGuard(nn.Module):
    """Add coordinated increments when several cycles of progress are at risk.

    Both networks receive the same 183 internal features. Only the first
    twelve actions may change. The 1/1024 action increment preserves the
    low-order history fields used by the SDK-compatible control law.
    """
    def __init__(self,prior):
        super().__init__()
        self.motion=ContactForecast(prior,'shiftA44',
              '61547e7f5d8c1295c2b94310f8df6b5b50799f9deaf245e917568fd17da53d10')
        self.hazard=ContactForecast(prior,'riskA44',
              '8e5cb4c12fb3435c1f7ab31d6b75629eff195a1dbd5e8bf29c1bd11c7a55e24f')

    def forward(self,obs,act,score,p,permission,units,basis,bounds):
        x=contact_inputs(obs,act,score)
        motion=self.motion(x)
        hazard=self.hazard(x)
        # The three logits describe a brief reversal, a weak 200 ms
        # interval or slow immediate progress. No physics measurements
        # from the training target are used when running the model.
        drop=smooth((hazard[:,8:9]+p['catch_dip'])/2.54)
        slow=smooth((hazard[:,9:10]+p['catch_horizon'])/3.18)
        ready=smooth((score-p['catch_gate'])/.108)
        high=obs[:,7:8]>.037
        onset=hazard[:,10:11]+p['catch_opening']
        soon=torch.where(high,smooth(onset/2.86),smooth(onset/2.33))*ready
        excess=hazard[:,10:11]-p['catch_spike']
        rapid=torch.where(high,smooth(excess/1.82),smooth(excess/1.98))
        need=torch.maximum(slow,p['catch_short']*drop)
        need=torch.maximum(need,p['catch_onset']*torch.maximum(soon,rapid))
        evidence=((-motion[:,15:16]*.52-motion[:,11:12]*.28-motion[:,12:13]*.20-.014)/.70).clamp(0.,1.)
        need=need*(1.-p['catch_urgency']*(1.-evidence))
        reserve=smooth((score-p['catch_lag'])/.101)*(.25+.75*evidence)
        alpha=torch.maximum(need,p['catch_cover']*reserve)
        gate=smooth((score-p['catch_threshold'])/p['catch_span'])
        tilt=((obs[:,4:5].abs()-.027)/.029).clamp(0.,1.)
        turn=((motion[:,14:15].abs()-.29)/1.62).clamp(0.,1.)
        atten=(1.-.64*tilt)*(1.-.48*turn)
        gain=permission*p['catch_gain']*gate*alpha*(1.-p['catch_stable']*(1.-atten))
        align=p['catch_align'];side=p['catch_side'];transfer=p['catch_transfer']
        weights=torch.cat((side,align,align,transfer,transfer,transfer,transfer,align,align,align),1)
        delta=torch.matmul(torch.tanh(motion[:,:10])*weights,basis)*gain
        delta=torch.maximum(-bounds,torch.minimum(bounds,delta))
        q=act[:,:12]
        previous=(q-obs[:,41:53])*units
        offset=q*units-obs[:,9:21]
        quantum=units*(64./LEG_GRID)
        up=torch.minimum((p['ratecap']-previous).clamp_min(0.),(.073-offset).clamp_min(0.))
        dn=torch.minimum((p['ratecap']+previous).clamp_min(0.),(.073+offset).clamp_min(0.))
        ticks=torch.maximum(-(dn/quantum).floor(),torch.minimum((up/quantum).floor(),delta.round()))
        pos=torch.where(gain>0.,q+ticks*(64./LEG_GRID),q)
        return torch.cat([pos,act[:,12:16]],1)


# Limit lateral velocity ripple using the forecast before the final command.
TRACK_START=len(CONFIG)
for _k,_lo,_hi,_val in [
        ('gain',0.,2.6,0.),('start',0.,1.,.45),('fade',.02,.67,.22),
        ('slide',-1.,1.65,.72),('bend',-1.,1.66,.73),('center',-.6,.6,0.),
        ('pitch',-.9,.9,0.),('yaw',-1.,1.,0.),('stiff',-.94,.94,0.),
        ('near',-.7,1.4,.65),('late',-.55,1.42,.38),('lead',-1.1,1.1,.0),
        ('mean',-.84,1.23,.03),('differential',-.9,1.2,0.),
        ('dead',.0,1.4,.01),('risk',.0,1.,.0),('rough',.0,1.,.32),
        ('limit',.1,1.,.87),('stress',.04,1.2,.63),('spur',-.51,1.6,.0),
        ('fitted',0.,2.,0.),('hips',0.,1.6,1.),('knees',0.,1.6,1.),
        ('steering',0.,1.45,1.),('first',0.,1.,.0),('incline',0.,1.,.19)]:
    _key='tempo_'+_k
    if _key in CONFIG:raise ValueError(_key)
    CONFIG[_key]=(_lo,_hi,_val,_val,_val)
TRACK_END=len(CONFIG)

class SupportResponse(nn.Module):
    """Predict near-term errors and trim the coordinated leg targets."""
    def __init__(self,prior):
        super().__init__()
        self.predict=ContactForecast(prior,'secondB34','1a9279edc08d5941345e6a71406178f9082177f821be733dc64f70ef04c54ac0')
        self.register_buffer('contact_units',torch.tensor([[.125,.25,.25]*4]))
        self.register_buffer('contact_axis',torch.tensor([[-1.,-1.,1.,1.]]))

    def forward(self,obs,act,score,p,permission,units,basis,bounds,progress):
        x=contact_inputs(obs,act,score)
        v=self.predict(x)
        cfg=lambda k:p['tempo_'+k]
        now=v[:,10:11];two=v[:,11:12];four=v[:,12:13];six=v[:,13:14];later=v[:,14:15]
        local=now+(two-now)*cfg('near')
        distant=four+(six-four)*cfg('late')
        # Blend velocity error, predicted rate and a lower-frequency target.
        average=v[:,16:17]
        fast=local+(local-four)*cfg('lead')
        slow=distant+(four-later)*cfg('differential')
        fast=fast+cfg('mean')*average
        slow=slow+cfg('mean')*average
        knee=v[:,19:20];yaw=v[:,20:21]
        pressure=v[:,23:24]+.41*v[:,24:25]
        signed=cfg('center')*v[:,21:22]
        hip=-cfg('slide')*fast+cfg('stiff')*pressure+signed
        roll=-cfg('bend')*slow-cfg('stiff')*pressure
        pitch=cfg('pitch')*knee
        steer=cfg('yaw')*yaw
        coast=-cfg('spur')*(-average-.42).clamp(0.,1.8)
        still=now*0.
        explicit=torch.cat((hip-coast,steer,still,roll-coast,still,still,still,still,pitch,still),1)
        leg_scale=cfg('hips');flex=cfg('knees');direction=cfg('steering')
        groups=torch.cat((leg_scale,direction,direction,flex,flex,flex,flex,direction,direction,direction),1)
        boost=torch.tanh(v[:,:10])*groups*cfg('fitted')
        activation=smooth((progress-cfg('start'))/cfg('fade'))
        ramp=activation+(1.-activation)*cfg('first')
        demand=torch.maximum(torch.maximum(local.abs(),four.abs()),average.abs())
        permit=smooth((demand-cfg('dead'))/.36)
        urgent=smooth((-average+.06)/.91)
        rough=smooth((score-cfg('stress'))/.31)
        tilt=smooth((obs[:,4:5].abs()-.012)/.043)
        gain=permission*cfg('gain')*ramp*(permit+(1.-permit)*urgent*cfg('risk'))
        gain=gain*(1.-cfg('rough')*rough)*(1.-cfg('incline')*tilt)
        # The speed head was trained on residuals normalized by 22 mm/s
        # at full lateral speed and 17 mm/s at half speed. The velocity
        # sample, current joint load and actual contact force are labels
        # only. All quantities below are functions of the 57 SDK inputs.
        burst=lambda k:p['burst_'+k]
        command=obs[:,7:8].clamp(.022,.06)
        stdev=.017+.005*smooth((command-.026)/.019)
        unit=stdev/command
        local_cycle=v[:,15:16]
        predicted=average+burst('short')*(local_cycle-average)
        trough=torch.minimum(four,six)+burst('low')
        weak=predicted+burst('early')*(torch.minimum(predicted,trough)-predicted)
        weak=weak+burst('lag')*(later-local)
        predicted_min=1.+unit*weak
        upside=.55-v[:,33:34]
        severe=predicted_min+burst('dip')*(torch.minimum(predicted_min,upside)-predicted_min)
        urgency=smooth((burst('edge')-severe)/burst('span'))
        fast_case=1.+unit*predicted
        brake=burst('high')*smooth((fast_case-(2.-burst('edge')))/burst('span'))
        weight=torch.maximum(urgency,brake)
        needed=weight*(1.+burst('boost')*smooth((.38-severe)/.29))
        gain=gain*(1.+burst('gate')*(needed-1.))
        # Trim steering and flexion errors when relief is active.
        gate=burst('gate')*weight
        ds=gate*burst('turn')*yaw
        dv=gate*burst('height')*pressure
        extra=torch.cat((still,ds,still,dv,still,still,still,still,still,still),1)
        explicit=explicit+extra
        step=torch.matmul(explicit.clamp(-1.53,1.53)+boost,basis)*gain
        cap=bounds*cfg('limit')
        leg=act[:,:12]
        previous=(leg-obs[:,41:53])*units
        offset=leg*units-obs[:,9:21]
        quantum=units*(64./LEG_GRID)
        inc=torch.minimum((p['ratecap']-previous).clamp_min(0.),(.073-offset).clamp_min(0.))
        dec=torch.minimum((p['ratecap']+previous).clamp_min(0.),(.073+offset).clamp_min(0.))
        high=torch.minimum(cap,inc/quantum).floor()
        low=torch.minimum(cap,dec/quantum).floor()
        ticks=torch.maximum(-low,torch.minimum(high,step.round()))
        next_leg=torch.where(gain>0.,leg+ticks*(64./LEG_GRID),leg)
        return torch.cat((next_leg,act[:,12:16]),1)

# Reallocate the estimated right-rear hip demand across supporting legs.
# Each adjustment is an integer number of complete encoder bins.
REAR_BEGIN=len(CONFIG)
for _name,_lo,_hi,_default in [
        ('gain',0.,1.,0.),('margin',.08,2.9,1.12),('extent',.15,3.2,1.83),
        ('first',0.,1.,.56),('cross',-.48,1.21,.71),('front',-.91,.96,.12),
        ('diagonal',-.68,.83,0.),('damp',.05,.92,.57),('age',-.45,.7,.08),
        ('air',.03,1.29,.67),('shift',-.63,.78,.12),('tilt',.029,.16,.089),
        ('lean',-.86,1.09,0.),('feedback',-.39,.78,.09),
        ('roll',-.26,.24,0.),('axle',-.37,.47,0.),('knee',-.38,.58,0.),
        ('support',-.78,.78,0.),('rise',-.11,.41,.02),
        ('drag',-.52,.39,0.),('extra',-.43,.76,0.)]:
    _key="rear_clip_"+_name
    if _key in CONFIG:raise ValueError(_key)
    CONFIG[_key]=(_lo,_hi,_default,_default,_default)
REAR_END=len(CONFIG)


# Adjust lateral feedback authority only when a short moving window is at risk.
BURST_BEGIN=len(CONFIG)
for _k,_lo,_hi,_val in [
        ('gate',0.,1.,0.),('edge',.17,1.13,.65),('span',.05,.68,.24),
        ('short',0.,1.,.22),('early',0.,1.,.18),('low',0.,1.,.29),
        ('dip',0.,1.,.17),('lag',-.31,.45,.04),('high',0.,1.,0.),
        ('boost',0.,1.5,.0),('turn',-.31,.31,0.),('height',-.32,.37,0.)]:
    _key='burst_'+_k
    if _key in CONFIG:raise ValueError(_key)
    CONFIG[_key]=(_lo,_hi,_val,_val,_val)
BURST_END=len(CONFIG)

# Adapt weight transfer during a persistent lean on high-traction ground.
BALANCE_FIRST=len(CONFIG)
for _field,_min,_max,_default in [
        ('enable',0.,1.,0.),('floor',.34,.94,.61),('span',.054,.44,.21),
        ('start',.05,.94,.55),('span_t',.06,.59,.28),('roll',.002,.046,.009),
        ('roll_width',.006,.04,.019),('velocity',-.061,.056,.011),('standing',0.,1.,.19),
        ('pressure',0.,1.,.11),('threshold',.59,3.48,1.61),('limit',.4,2.9,1.2),
        ('force',-.14,.18,.0),('bias',-.019,.019,0.),('camber',-.02,.02,0.),
        ('phase',-.024,.024,0.),('interval',-.039,.039,0.),('lift',-.0017,.0026,0.),
        ('leg',-.0018,.0018,0.),('sag',-.045,.051,0.),('rate',-.016,.019,0.),
        ('dx',-.013,.013,0.),('yaw',-.023,.023,0.),('step',-.016,.019,0.),
        ('twist',-.008,.008,0.),('steady',-.48,.61,0.),('cycle',-.58,.58,0.),
        ('shift',-.58,.58,0.),('support',-.046,.046,0.),('drive',-.18,.18,0.),
        ('lean',-.004,.004,0.),('velocity_bias',-.004,.004,0.)]:
    _key='payload_'+_field
    if _key in CONFIG:raise ValueError(_key)
    CONFIG[_key]=(_min,_max,_default,_default,_default)
BALANCE_LAST=len(CONFIG)

# Signed corrections to the support transfer at the start of pure yaw.
# They decay before the phase carrier switches to integral feedback.
PIVOT_GRID=24
PIVOT_SPACING=.10
PIVOT_CHANNELS=('slide','twist','open','cross','pitch','steer_leg','front',
                'support','bend','roll','forward','steer')
PIVOT_BEGIN=len(CONFIG)
for _mode in PIVOT_CHANNELS:
    for _knot in range(PIVOT_GRID):
        CONFIG['yaw_curve_'+_mode+'_%02d'%_knot]=(-1.,1.,0.,0.,0.)
PIVOT_END=len(CONFIG)

# Calibrated odometry for a pure yaw command. The previous controller
# follows exactly the same arithmetic with both innovations disabled.
SPIN_OBSERVER_BEGIN=len(CONFIG)
for _name,_lo,_hi,_v in [
        ('mix',0.,1.15,0.),('lat',-.02,.9,0.),('vx',-.2,1.8,0.),
        ('yaw',-.45,.45,0.),('mix_long',0.,1.,.42),('mix_near',0.,1.,.52),
        ('bias_y',-.0035,.0035,0.),('bias_x',-.0037,.0037,0.),
        ('on',0.,.92,.46),('tilt',.025,.18,.085),('limit',.008,.067,.041),
        ('vx_damping',0.,1.,.19),('drive',0.,1.,.67),
        ('drift_bias',-.005,.005,0.),('shift',-.035,.045,0.)]:
    _key='observer_'+_name
    if _key in CONFIG:raise ValueError(_key)
    CONFIG[_key]=(_lo,_hi,_v,_v,_v)
SPIN_OBSERVER_END=len(CONFIG)

def yaw_velocity_inputs(obs,zero,scale,front,side):
    """Estimate wheel contact kinematics and support from the SDK sample."""
    q=obs[:,9:21]+zero[:,:12]
    vel=obs[:,25:37]*20.
    old=obs[:,41:53]*scale[:,:12]
    err=old-obs[:,9:21]
    tau=80.*err-2.*vel
    hip=vel[:,::3]
    thigh=vel[:,1::3]
    knee=vel[:,2::3]
    ab=q[:,::3];a=q[:,1::3];b=a+q[:,2::3]
    sx=.18*(a.sin()+b.sin());sz=.18*(a.cos()+b.cos())
    foot_x=front*.2277+sx
    foot_y=side*(.0574+.142291*ab.cos())-(sz+.081)*ab.sin()
    vz=sx*thigh+.18*b.sin()*knee
    axle=sz*thigh+.18*b.cos()*knee
    wx,wy,w=(obs[:,:3]*4.).split(1,dim=1)
    rim=obs[:,37:41]*20.
    spin=rim+thigh+knee
    # Linearized contact velocities and a set of alternative normal
    # force estimates. Calibration is learned from noisy states.
    vy=(sz+.081)*(hip-wx)-w*foot_x-vz*ab.sin()
    vx=(sz+.081)*wy+w*foot_y-axle-.081*spin
    vertical=-sz*ab.sin()+.142291*side*ab.cos()
    contact_vz=vz*ab.cos()-vertical*hip+wx*foot_y-wy*foot_x
    weight=(-front*tau[:,2::3]-.15).clamp(0.,6.)
    normal=weight.square()
    frac=normal/normal.sum(1,True).clamp_min(.1)
    forward=(vx*frac).sum(1,True);lateral=(vy*frac).sum(1,True)
    last=obs[:,53:57]*5.
    wheels=last-rim
    return torch.cat([obs[:,:5],q,vel,err,tau,tau.abs(),weight,frac,last,rim,wheels,
                 hip,vx,vy,contact_vz,foot_y,foot_x,sz,vx*frac,vy*frac,forward,lateral,
                 vx*weight,vy*weight,frac*contact_vz,hip*weight],1)

# Corrections to slow isolated positive yaw after the initial contact swap.
# Zero gains preserve every preceding motion. Shared observations are
# available on the standard SDK and require no extra history.
RATE_FEATURES=('bias','gyro','forecast','mean','center','floor','high','lead',
               'c','s','c2','s2','loss_c','loss_s','exchange','bank')
RATE_CHANNELS=('wheel','twist','steer','extension')
RATE_BEGIN=len(CONFIG)
for _channel in RATE_CHANNELS:
    for _part in RATE_FEATURES:
        _key='rotor_'+_channel+'_'+_part
        if _key in CONFIG:raise ValueError(_key)
        CONFIG[_key]=(-1.8,1.8,0.,0.,0.)
RATE_END=len(CONFIG)

# Only the pure slow turn uses this profile. The controller already
# measures stance progress in the magnitude of the phase command.
# Zero offsets keep all previous parameter banks usable without edits.
SETTLED_ADJUSTMENTS=dict(yaw_d=.12,yaw_w=3.6,yaw_servo=1.18,yaw_feedback=.54,
    roll_d=.06,drive_slew=.11,lowpass_knee=.17,coast_filter=.18,coast_return=.63,
    angle_hr=.018,angle_fl=.012,spin_support=.03,rate=.11,wheel_mix=1.85)
for _key,_bound in SETTLED_ADJUSTMENTS.items():
    if 'settled_'+_key in CONFIG or _key not in CONFIG:raise ValueError(_key)
    CONFIG['settled_'+_key]=(-_bound,_bound,0.,0.,0.)
CONFIG['settled_on']=(.44,.84,.62,.62,.62)
CONFIG['settled_time']=(.09,.41,.22,.22,.22)

# At launch the supporting legs and measured wheel speed still reflect
# standing. Separate their correction from the subsequent stance change.
DEPARTURE_ADJUSTMENTS=dict(SETTLED_ADJUSTMENTS,entry_steer=2.8,intro_soft=.28,
    acquire_rate=1.15,onset_rate=.21,spin_fade=1.45,transfer_band=.11,transfer_hip=.38,
    transfer_wheel=7.,coast_onset=.27,pivot_brake=.22,pivot_rear=.63,
    pivot_couple=.62,arc_drive=.38,spin_torso=.16,spin_drive=3.7)
for _key,_bound in DEPARTURE_ADJUSTMENTS.items():
    if 'departing_'+_key in CONFIG or _key not in CONFIG:raise ValueError(_key)
    CONFIG['departing_'+_key]=(-_bound,_bound,0.,0.,0.)
CONFIG['departing_on']=(.07,.52,.263,.263,.263)
CONFIG['departing_time']=(.04,.29,.112,.112,.112)

# Gain scheduling during the transition to a turning gait. Keep the
# standing position and all position and torque limits unchanged.
EXCHANGE_ADJUSTMENTS=dict(yaw_d=.18,yaw_w=4.5,yaw_servo=1.3,yaw_feedback=.72,
    roll_d=.076,rate=.23,spin_support=.026,drive_slew=.165,transfer_hip=.42,
    transfer_band=.114,transfer_wheel=8.,spin_fade=1.58,acquire_rate=1.65,
    spin_torso=.21,spin_drive=4.3,wheel_mix=2.4,entry_steer=2.3,lowpass_knee=.31)
for _key,_bound in EXCHANGE_ADJUSTMENTS.items():
    if 'exchange_'+_key in CONFIG or _key not in CONFIG:raise ValueError(_key)
    CONFIG['exchange_'+_key]=(-_bound,_bound,0.,0.,0.)
for _key,(_lo,_hi,_default) in dict(start=(.142,.452,.263),rise=(.022,.226,.108),
    end=(.501,.886,.664),fall=(.024,.28,.118),knee=(.021,.257,.077),
    span=(.015,.318,.106),cross=(0.,1.6,.32),blend=(0.,1.,.46),tail=(0.,1.,0.),
    cap=(.024,.23,.077),soften=(0.,1.,0.)).items():
    if 'exchange_'+_key in CONFIG:raise ValueError(_key)
    CONFIG['exchange_'+_key]=(_lo,_hi,_default,_default,_default)
# On rougher contact the yaw response can contain a persistent component
# synchronized to the gait. Only activate after entry into a pure slow spin.
# The development controller and the deployable controller share this table.
CYCLIC_TURN=dict(twist_c=.012,twist_s=.012,sway_c=.009,sway_s=.009,
    steer_c=.48,steer_s=.48,drive_c=.21,drive_s=.21,track_c=.068,track_s=.068,
    fold_c=.009,fold_s=.009,lean_c=.011,lean_s=.011)
CYCLIC_GAINS=dict(yaw_d=.148,yaw_w=3.7,yaw_servo=1.15,yaw_feedback=.58,
    drive_slew=.115,spin_support=.023,roll_d=.049,rate=.109,wheel_mix=1.82)
for _k,_d in {**CYCLIC_TURN,**CYCLIC_GAINS}.items():
    if 'cyclic_'+_k in CONFIG:raise ValueError(_k)
    CONFIG['cyclic_'+_k]=(-_d,_d,0.,0.,0.)
for _k,(_a,_b,_d) in dict(enable=(0.,1.,0.),memory=(.008,.107,.028),
        axis=(-1.1,1.1,.27),floor=(.0,.048,.012),band=(.006,.058,.024),
        minimum=(0.,1.,.0),soften=(0.,1.,.31),high=(.055,.235,.143)).items():
    if 'cyclic_'+_k in CONFIG:raise ValueError(_k)
    CONFIG['cyclic_'+_k]=(_a,_b,_d,_d,_d)

# Causal rate filtering for the switch from standing to turning.
# This is a separate short-lived packet from the settled yaw estimator.
TURN_FILTER_GAINS=dict(yaw_d=.17,yaw_w=4.3,yaw_feedback=.68,yaw_servo=1.27,roll_d=.062,
    transfer_hip=.44,transfer_wheel=7.2,entry_steer=2.45,drive_slew=.143,
    spin_fade=1.26,rate=.21,spin_support=.022,acquire_rate=1.47)
for _k,_b in TURN_FILTER_GAINS.items():
    if 'shock_'+_k in CONFIG:raise ValueError(_k)
    CONFIG['shock_'+_k]=(-_b,_b,0.,0.,0.)
for _k,(_l,_u,_v) in dict(enable=(0.,1.,0.),history=(.19,.96,.625),cross=(0.,1.46,.32),
        floor=(.0,.17,.034),span=(.015,.212,.095),minimum=(0.,1.,.12),
        start=(.095,.436,.213),rise=(.025,.22,.097),end=(.518,.883,.697),fall=(.034,.268,.164),
        hip=(-.23,1.,.47),wheel=(-.23,1.,.51),roll=(-.26,1.,.46),motion=(-.28,1.,.49),
        brace=(-.24,1.,.33),steer=(-.24,1.,.38),tighten=(0.,1.,.24)).items():
    if 'shock_'+_k in CONFIG:raise ValueError(_k)
    CONFIG['shock_'+_k]=(_l,_u,_v,_v,_v)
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

def step_schedule(vy,vx,wz):
    """Activate balance control through a band of slow sidestep speeds.

    Use the full-step threshold for both coefficients and phase tracking.
    Actual velocity demand, displacement feedback, phase rate, target hub
    speed and all observations retain their original units and values.
    """
    weight=(vy>=.01500).float()*smooth((.048-vy)/.005)
    weight=weight*smooth((.004-vx.abs()-wz.abs())/.003)
    return vy+weight*(.05-vy)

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
        self.register_buffer('watch_units',torch.tensor([[1.,2.,4.,8.,16.,32.,64.,128.,256.,512.,1024.,2048.]]))

        self.paired_trim=PairedTrim(prior) if adaptive else None
        self.load_policy=LoadPolicy(prior) if adaptive else None
        self.response=ContactResponse(prior) if adaptive else None
        self.rim_adjust=WheelAdjustment(prior) if adaptive else None
        self.motion_forecast=MotionForecast(prior) if adaptive else None
        self.initial_forecast=MotionForecast(prior,True) if adaptive else None
        self.impulse_response=ImpulseResponse(prior) if adaptive else None
        self.support_effort=SupportEffort(prior) if adaptive else None
        self.contact_correction=ContactCorrection(prior) if adaptive else None
        self.contact_guard=ContactGuard(prior) if adaptive else None
        self.secondary_guard=SupportResponse(prior) if adaptive else None
        self.yaw_observer=ContactForecast(prior,'pivotA73','749f918c1aaabd5f86aa515516d5f35252868495fb050b68a79b324ab1f04fb5') if adaptive else None
        self.register_buffer('spin_prediction_scale',torch.tensor([[.031,.026]]))
        self.register_buffer('spin_average_scale',torch.tensor([[.012,.011]]))
        self.register_buffer('yaw_centers',torch.arange(PIVOT_GRID,dtype=torch.float32)[None])
        self.contact_stage2=ContactCorrection(prior,948) if adaptive else None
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

        self.register_buffer('shock_digits',torch.tensor([[3.,0.,0.,1.,0.,0.,0.,0.,0.,2.,0.,0.]]))
        self.register_buffer('cyclic_digits',torch.tensor([[1.,0.,0.,3.,0.,0.,1.,0.,0.,3.,0.,0.]]))
        self.register_buffer('roll_digits',torch.tensor([[2.,0.,0.,3.,0.,0.,0.,0.,0.,2.,0.,0.]]))
        masks=torch.zeros((len(BRIDGE_GROUPS),len(KEYS)))
        reference=torch.zeros((1,len(KEYS)))
        for name,(index,value)in BRIDGE_ENTRY.items():
            masks[index,KEYS.index(name)]=1.
            reference[0,KEYS.index(name)]=value
        self.register_buffer('bridge_mask',masks)
        self.register_buffer('bridge_ref',reference)
        band_mask=torch.zeros((1,len(KEYS)))
        band_reference=torch.zeros_like(band_mask)
        for field,value in CONFIDENCE_BASE.items():
            band_mask[0,KEYS.index(field)]=1.
            band_reference[0,KEYS.index(field)]=value
        self.register_buffer('confident_mask',band_mask)
        self.register_buffer('confident_ref',band_reference)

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


    def store_roll(self,raw,tagged,current):
        # Choose the closest point in the joint-action lattice that
        # represents both states. The quantization error is <=8 grid units.
        z=tagged*LEG_GRID
        low=(z-4.*torch.floor(z*.25))/LEG_GRID
        high=self.retain_turn((raw-low)*.25,current,self.roll_digits)
        paired=4.*high+low
        # When subtracting low crosses a power of two, the closest point
        # can be one float32 ulp beyond the half-spacing. Correct the tie
        # toward raw, keeping all four base-four digits unchanged.
        diff=paired-raw
        return torch.where(diff.abs()>8./LEG_GRID,paired-diff.sign()*(16./LEG_GRID),paired)

    def recall_roll(self,action):
        upper=torch.floor((action*LEG_GRID)*.25)/LEG_GRID
        known,x=self.read_turn(upper,self.roll_digits)
        trim,_=self.read_turn(action,self.trim_pattern)
        return known&trim,x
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
        scheduled=step_schedule(vy,vx,wz)
        wx,wy,omega=(obs[:,:3]*4.).split(1,dim=1)
        r,pitch=-obs[:,4:5],obs[:,3:4]
        prev=obs[:,41:]
        old=self.zero+self.scale*prev
        wheels=old[:,12:]
        S,F,D=self.side,self.front,self.diag
        # A smooth transition to rolling at zero lateral and angular speed.
        activity=vy.abs()+.82*wz.abs()
        step=smooth(activity/.022)
        step=torch.maximum(step,smooth((scheduled-activity)/.012)*(activity<.022).float())
        # Measure the previous differential motion. The factory policy has no
        # such phasing, so acquire a common startup phase after a mode change.
        amplitude=self.stride_amplitude*p['quadrature'] if self.adaptive else self.stride_amplitude
        c=(wheels*D).mean(1,True)/amplitude
        s=(wheels*F).mean(1,True)/amplitude
        rad=(c*c+s*s+1e-12).sqrt()
        feedback=(p['loop']>.0001)&(step>.999)&((activity>.022)|((vy>=.01500)&(scheduled>vy)))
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
            pivot_turn,_=self.read_turn(prev[:,:12])
            pivot_arc,_=self.read_turn(prev[:,:12],self.arc_pattern)
            pivot_cmd=(scheduled>.041)&(vy<.062)&((vx.abs()+wz.abs())<.0005)
            pivot_entry=(p['pivot_entry_enable']>.5)&pivot_cmd&feedback
            pivot_entry=pivot_entry&marked&(~rolling_pair)&(pivot_turn|pivot_arc)&(rad>.019)&(rad<1.72)
            pivot_entry=pivot_entry&(narrowed>.018)&(obs[:,5:6]<-.95)
            # An old low-speed roll has two equal left wheel targets and
            # the rolling leg grid. Ignore other velocities and recovery.
            launch=rolling_pair&pivot_cmd&feedback&(p['launch_use']>.5)
            forward_speed=-wheels.mean(1,True)
            launch=launch&(forward_speed>.26)&(forward_speed<1.07)
            launch=launch&(narrowed<.042)&(narrowed>-.066)&(obs[:,5:6]<-.955)
            active=active|pivot_entry|launch
            # The open-loop differential radius approaches 1.0 at the
            # end of a ramp. The closed-loop heading uses only 0.50..0.99.
            # Never decode the final open-loop sample as a saturated yaw.
            open_radius=((rad>.992)|(~marked))&feedback&pivot_cmd&(~rolling_pair)
            open_radius=open_radius&(~pivot_entry)&(~launch)
            active=active&(~open_radius)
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
            lateral_heading=feedback&(p['head_range']>.035)&(scheduled>.024)
            lateral_heading=lateral_heading&((vx.abs()+wz.abs())<.004)&(p['side_integral']>.99)
            steps=(duration*50.).round().clamp_min(2.)
            # Preserve rotation of the active diagonal pair or acquire
            # a fixed target for this one control tick. Keep angle and
            # phase radius independent during the handoff.
            pivot_theta=(2.*math.pi)*p['pivot_entry_phase']
            pivot_c=torch.where(p['pivot_entry_fixed']>.5,torch.ones_like(c),c)
            pivot_s=torch.where(p['pivot_entry_fixed']>.5,torch.zeros_like(s),s)
            pivot_real=pivot_c*pivot_theta.cos()-pivot_s*pivot_theta.sin()
            pivot_imag=pivot_s*pivot_theta.cos()+pivot_c*pivot_theta.sin()
            c=torch.where(pivot_entry,pivot_real,c)
            s=torch.where(pivot_entry,pivot_imag,s)
            pivot_ratio=((narrowed+.05-p['pivot_entry_low'])/p['pivot_entry_span']).clamp(0.,1.)
            pivot_ratio=pivot_ratio.pow(p['pivot_entry_power'])
            pivot_u=p['pivot_entry_floor']+(p['pivot_entry_cap']-p['pivot_entry_floor'])*pivot_ratio
            pivot_angle=(p['pivot_entry_bias']+p['pivot_entry_rate']*omega).clamp(-.04,.04)
            pivot_h=(pivot_angle/p['head_range'].clamp_min(.05)).clamp(-.8,.8)
            pivot_ticks=(pivot_u*steps).round()
            pivot_clock=.46*(pivot_ticks+.4*pivot_h)/steps
            pivot_clock=torch.where(pivot_ticks>=steps,.745+.245*pivot_h,pivot_clock)
            previous=torch.where(pivot_entry,pivot_clock,previous)
            launch_angle=(2.*math.pi)*p['launch_phase']
            c=torch.where(launch,launch_angle.cos(),c)
            s=torch.where(launch,launch_angle.sin(),s)
            shift=p['launch_time']+p['launch_width']*(narrowed+.006)
            angle=(p['launch_bias']+p['launch_brake']*omega).clamp(-.043,.043)
            align=(angle/p['head_range'].clamp_min(.05)).clamp(-.81,.81)
            tick=(shift.clamp(0.,.231)*steps).round()
            previous=torch.where(launch,.46*(tick+.4*align)/steps,previous)
            # Time and phase are separate decisions. A warm start uses
            # the actual previous wheel and leg targets. Arbitrary factory
            # action histories do not identify a stopped low-speed gait.
            driving=rolling_pair&(forward_speed>.26)&(forward_speed<1.07)
            primed=pivot_cmd&feedback&(narrowed>.057)&(obs[:,5:6]<-.955)
            parked=primed&still&(~rolling_pair)&(p['resume_still_enable']>.5)
            rolling=primed&driving&(p['resume_driving_enable']>.5)
            warm_entry=parked|rolling
            def setting(name):
                return torch.where(rolling,p['resume_driving_'+name],p['resume_still_'+name])
            theta=(2.*math.pi)*setting('phase')
            c=torch.where(warm_entry,theta.cos(),c)
            s=torch.where(warm_entry,theta.sin(),s)
            lean=(setting('bias')+setting('turn')*omega).clamp(-.04,.04)
            subphase=(lean/p['head_range'].clamp_min(.05)).clamp(-.81,.81)
            time=(setting('time')+setting('adjust')*(narrowed-.128)).clamp(.25,1.)
            resume_clock=.46*((time*steps).round()+.4*subphase)/steps
            previous=torch.where(warm_entry,resume_clock,previous)
            active=active|warm_entry
            resume_trust=setting('trust')
            resume_retain=setting('retain')
            resume_speed=setting('speed')
            timing=previous*(steps/.46)
            stamp=timing.round()
            subclock=(timing-stamp)*2.5
            timed=torch.where(active,stamp,torch.zeros_like(stamp))
            start_progress=((timed+1.)/steps).clamp(0.,1.)
            progress=torch.where(lateral_heading,start_progress,progress)
            # The entry clock is recovered from the preceding command, so
            # no hidden state or extra SDK inputs are required.
            active_entry=lateral_heading.float()*smooth((scheduled-.032)/.014)*smooth((.078-vy)/.019)
            active_entry=active_entry*smooth((.001-vx.abs()-wz.abs())/.001)
            # Recover prior error, before changing the gains applied to it.
            cruising=previous>=.49
            early_angle=torch.where(active&marked,subclock,torch.zeros_like(subclock))
            error=torch.where(cruising,(previous-.745)/.245,early_angle).clamp(-1.,1.)
            measured=(error*p['head_range']).abs()
            # Undo the rolling correction to isolate the preceding
            # speed-integral state. Do not integrate a second time here.
            saved_ok,retained=self.recall_roll(prev[:,:12])
            retained=torch.where(cruising&saved_ok,retained,torch.zeros_like(retained))
            margin=p['side_roll_margin']
            offset_bias=p['side_roll_cap']*retained.sign()*(retained.abs()-margin).clamp_min(0.)/(1.-margin)
            center=(1.+p['x_center'])/(1.-p['x_center']).clamp_min(.45)
            base_speed=-(vx*p['x_gain']+p['ff_x']*vy)/.081
            energy=(wheels*S).mean(1,True)+center*(wheels.mean(1,True)-base_speed-offset_bias)
            demand=(energy-p['trust_center']).abs()
            slow=p['trust_speed']*(demand-p['trust_window']).clamp_min(0.)
            slow=slow+p['trust_drift']*(retained.abs()-.22).clamp_min(0.)
            tilt=p['trust_roll']*(-r-p['trust_tilt']).clamp_min(0.)
            tilt=tilt+p['trust_pitch']*(pitch.abs()-.008).clamp_min(0.)
            rate=p['trust_gyro']*(wx.abs()-.129).clamp_min(0.)
            stress=measured+tilt+rate+cruising.float()*slow.clamp_max(.1)
            risk=smooth((stress-p['trust_angle'])/p['trust_width'])

            # Use only the last packet and raw previous action. Never feed
            # the model the floor inclination, motor force or body pose.
            watch_enable=(active_entry>.025)&(p['watch_use']>.5)
            watch_digit=torch.floor(prev[:,:12]*(LEG_GRID/16.))
            watch_digit=watch_digit-2.*torch.floor(watch_digit*.5)
            watch_encoded=(watch_digit*self.watch_units).sum(1,True)-2560.
            watch_open,_=self.read_turn(prev[:,:12],self.opening_pattern)
            watch_valid=marked&(watch_open|saved_ok)&active&(watch_encoded>=0.)&(watch_encoded<=511.)
            watch_velocity=(.28*wx.abs()+.36*wy.abs()+.36*omega.abs())
            watch_enter=1.-smooth((progress-.09)/.18)
            watch_gyro=((watch_velocity-p['watch_gyro_floor'])/.067).clamp(-.72,1.92)
            watch_roll=(-r-p['watch_roll_floor']-.0062*watch_enter)/.012
            watch_roll=watch_roll.clamp(-.61,1.67)
            watch_roll=torch.where(watch_roll<0.,p['watch_slope']*watch_roll,watch_roll)
            watch_pitch=((pitch.abs()-p['watch_pitch_floor'])/.0105).clamp(-.53,1.74)
            watch_turn=((measured-.005)/.022).clamp(0.,1.61)
            watch_drive=((demand-.005)/.0125).clamp(-.37,1.4)*cruising.float()
            watch_target=.137+p['watch_early']*(1.-cruising.float())
            watch_target=watch_target+p['watch_gyro']*watch_gyro+p['watch_roll']*watch_roll
            watch_target=watch_target+p['watch_pitch']*watch_pitch+p['watch_angle']*watch_turn
            watch_target=(watch_target+p['watch_motion']*watch_drive).clamp(0.,1.)
            watch_old=torch.where(watch_valid,watch_encoded/511.,torch.zeros_like(watch_encoded)+.159)
            watch_old=torch.where(pivot_entry,p['pivot_entry_trust'],watch_old)
            watch_old=torch.where(launch,p['launch_trust'],watch_old)
            watch_old=torch.where(warm_entry,resume_trust,watch_old)
            watch_rate=torch.where(watch_target>=watch_old,p['watch_rise'],p['watch_relax'])
            watch_next=(watch_old+watch_rate*(watch_target-watch_old)).clamp(0.,1.)
            watch_strength=smooth((watch_next-p['watch_floor'])/p['watch_width'])*watch_enable.float()
            watch_entry=1.-p['watch_entry']*watch_strength
            watch_aid=1.-p['watch_assist']*watch_strength
            watch_local=1.-p['watch_local']*watch_strength
            risk=risk+p['watch_hold']*watch_strength*(1.-risk)
            span=torch.minimum(1.-p['trust_begin'],p['trust_span'])
            after=smooth((progress-p['trust_begin'])/span)
            weight=(p['trust_floor']+(p['trust_late']-p['trust_floor'])*(1.-risk))*after
            ratio=active_entry*p['trust_gait']*(1.-weight)*self.confident_mask
            alt=parameters+(self.confident_ref-parameters)*ratio
            parameters=torch.where(ratio>=1.,self.confident_ref,torch.where(ratio>0.,alt,parameters))
            p=dict(zip(KEYS,parameters.split(1,dim=1)))

            window=smooth((p['bridge_end']-progress)/torch.minimum(p['bridge_end'],p['bridge_span']))
            groups=torch.cat([p['bridge_'+k]for k in BRIDGE_GROUPS],1)
            frac=active_entry*window*(groups@self.bridge_mask)
            recast=parameters+(self.bridge_ref-parameters)*frac
            parameters=torch.where(frac>=1.,self.bridge_ref,torch.where(frac>0.,recast,parameters))
            p=dict(zip(KEYS,parameters.split(1,dim=1)))
            # Initial support transfer and regular stepping have distinct
            # feedback needs. Interpolate bounded rate and posture gains
            # using the existing phase signal, with no additional sensors.
            settle=smooth((wz-.033)/.011)*smooth((.067-wz)/.011)
            settle=settle*smooth((.001-vx.abs()-vy.abs())/.001)*feedback.float()
            outset=settle*(1.-smooth((progress-p['departing_on'])/p['departing_time']))
            for key in DEPARTURE_ADJUSTMENTS:
                low,high=CONFIG[key][:2]
                request=(p[key]+p['departing_'+key]).clamp(low,high)
                p[key]=p[key]+outset*(request-p[key])
            settle=settle*smooth((progress-p['settled_on'])/p['settled_time'])
            for key in SETTLED_ADJUSTMENTS:
                low,high=CONFIG[key][:2]
                request=(p[key]+p['settled_'+key]).clamp(low,high)
                p[key]=p[key]+settle*(request-p[key])
            # Schedule damping using the same onboard measurements that
            # drive the servo. The body rate is kept intact for pose and
            # recovery decisions. Only the commanded response is exchange_adjusted.
            exchange_yaw_only=smooth((wz-.033)/.011)*smooth((.067-wz)/.011)
            exchange_yaw_only=exchange_yaw_only*smooth((.001-vx.abs()-vy.abs())/.001)*feedback.float()
            exchange_yaw_only=exchange_yaw_only*(1.-smooth((r.abs()+pitch.abs()-.063)/.045))
            exchange_settling=smooth((progress-p['exchange_start'])/p['exchange_rise'])
            exchange_falling=smooth((progress-p['exchange_end'])/p['exchange_fall'])
            turning_window=exchange_yaw_only*exchange_settling*(1.-exchange_falling*(1.-p['exchange_tail']))
            exchange_level=(wz-omega).abs()+p['exchange_cross']*wx.abs()
            exchange_demand=smooth((exchange_level-p['exchange_knee'])/p['exchange_span'])
            exchange_weight=turning_window*(p['exchange_blend']+(1.-p['exchange_blend'])*exchange_demand)
            for key in EXCHANGE_ADJUSTMENTS:
                low,high=CONFIG[key][:2]
                exchange_adjusted=(p[key]+p['exchange_'+key]).clamp(low,high)
                p[key]=p[key]+exchange_weight*(exchange_adjusted-p[key])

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
            # Average the contrast of wheel heights. Instantaneous
            # displacement can come from a lifted wheel or from gyro noise.
            incline_mode=pivot_cmd&lateral_heading&(p['incline_on']>.5)
            upper=torch.floor(prev[:,:12]*(LEG_GRID*.25))/LEG_GRID
            pitch_ok,pitch_history=self.read_turn(upper,self.roll_digits)
            pitch_ok=pitch_ok&watch_open&active&(~ready)
            sensed=(slope+p['incline_bias']).clamp(-.028,.028)
            previous_pitch=torch.where(pitch_ok,.036*pitch_history,torch.zeros_like(sensed))
            pace=torch.where(pitch_ok,p['incline_rate'],p['incline_seed'])
            incline=(previous_pitch+pace*(sensed-previous_pitch)).clamp(-.032,.032)
            support=smooth((incline.abs()-p['incline_floor'])/p['incline_width'])
            positive=1.+(p['incline_uphill']-1.)*smooth(incline/.003)
            tilt_force=p['incline_assist']*positive*incline*support
            cap=p['incline_cap']
            tilt_force=torch.maximum(-cap,torch.minimum(cap,tilt_force))
            coast=smooth((progress-.47)/.51)
            incline_lead=tilt_force*(1.+coast*(p['incline_late']-1.))
            assisted=incline_lead+(1.-support)*uphill*p['incline_old']
            uphill=torch.where(incline_mode&(~ready),assisted,uphill)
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
            roll_active=smooth((share-.86)/.12)*smooth((scheduled-.022)/.014)
            roll_active=roll_active*feedback.float()*smooth(p['side_roll_i']/.07)
            prior_x=(prev[:,:12]*self.scale[:,:12]*self.side_mode).sum(1,True)
            roll_state=((prior_x-p['side_roll_ref'])/p['side_roll_span']).clamp(-1.,1.)*ready.float()

            # Outside the narrow positive step keep the previous estimate.
            # On entry accept only the paired stance and roll markers.
            carry=(p['carry_roll']>.5)&lateral_heading&(p['trim_roll']>.5)&((vx.abs()+wz.abs())<.001)
            good_code,history=self.recall_roll(prev[:,:12])
            roll_state=torch.where(carry&good_code&ready,history,roll_state)
            roll_state=torch.where(pivot_entry,p['pivot_entry_retain'],roll_state)
            roll_state=torch.where(warm_entry,resume_retain,roll_state)
            # For a small angular error, vx_body = vy_body * yaw tracks
            # the initial transverse axis. Heading is desired minus sensed.
            curve=(vy*heading*theta_limit*p['carry_curve']).clamp(-.006,.006)
            error_x=(odom_x-vx-p['side_roll_zero']+carry.float()*curve).clamp(-.11,.11)

            # At cruising speed the memory is now used for drift. Apply
            # only a bounded instantaneous feedforward through the leaky
            # integral. The original median bias remains common to both.
            side_grade=(slope+p['incline_bias']).clamp(-.018,.018)
            side_gate=smooth((side_grade.abs()-p['incline_floor'])/p['incline_width'])
            speed_bias=(p['incline_zero']*side_grade*side_gate).clamp(-.003,.003)
            error_x=torch.where(incline_mode&ready,error_x-speed_bias,error_x).clamp(-.11,.11)
            next_x=((1.-p['side_roll_leak'])*roll_state+
                    p['side_roll_i']*error_x/p['side_roll_cap']).clamp(-1.,1.)*ready.float()
            initial=(-uphill*p['grade_keep']/p['side_roll_cap']).clamp(-1.,1.)
            hold=p['incline_keep']*tilt_force/p['side_roll_cap']
            retain=-(hold+support*incline.sign()*p['incline_settle']).clamp(-.9,.9)
            initial=torch.where(incline_mode,retain,initial)
            next_x=next_x+(~ready).float()*initial
            def wheel_bias(value):
                mag=value.abs()
                dead=p['side_roll_margin']
                return roll_active*p['side_roll_cap']*value.sign()*(mag-dead).clamp_min(0.)/(1.-dead)
            old_turn=(wheels*S).mean(1,True)+ratio*(wheels.mean(1,True)-common0)
            old_turn=old_turn-ratio*wheel_bias(roll_state)
            old_turn=torch.where(pivot_entry,p['pivot_entry_speed'],old_turn)
            old_turn=torch.where(launch,p['launch_speed'],old_turn)
            old_turn=torch.where(warm_entry,resume_speed,old_turn)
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
            # Estimate slip during isolated pivoting, including the brief
            # transfer between the supporting diagonals. Clamp the innovations
            # before accumulating them in the yaw branch's original integrator.
            turn_features=yaw_velocity_inputs(obs,self.zero,self.scale,F,S)
            turn_prediction=self.yaw_observer(turn_features)
            obs_cfg=lambda key:p['observer_'+key]
            obs_gain=smooth((wz-.024)/.019)*smooth((.077-wz)/.019)
            obs_gain=obs_gain*smooth((.002-vx.abs()-vy.abs())/.0015)
            obs_gain=obs_gain*smooth((obs_cfg('tilt')-r.abs()-pitch.abs())/.024)
            obs_gain=obs_gain*retain.float()*ready.float()*smooth((progress-obs_cfg('on'))/.078)
            vel_instant=.5*(turn_prediction[:,0:2]+turn_prediction[:,2:4])
            vel_early=vel_instant*self.spin_prediction_scale
            vel_near=vel_early+obs_cfg('mix_near')*(turn_prediction[:,4:6]*.019-vel_early)
            vel_long=.5*(turn_prediction[:,6:8]*self.spin_average_scale+turn_prediction[:,8:10]*.007)
            vel_blend=vel_near+obs_cfg('mix_long')*(vel_long-vel_near)
            vel_x,vel_y=vel_blend.split(1,1)
            allowed=obs_cfg('limit')
            observed_y=vel_y+obs_cfg('bias_y')
            adjust=obs_cfg('mix')*(odom-observed_y)+obs_cfg('drift_bias')
            adjust=torch.maximum(-allowed,torch.minimum(allowed,adjust))
            error=(error+obs_gain*adjust).clamp(-.14,.14)
            fine_stepping=obs_cfg('lat')*observed_y
            vy_cmd=vy_cmd-obs_gain*fine_stepping.clamp(-.009,.009)
            body_shift=obs_gain*obs_cfg('shift')*(observed_y/.023).clamp(-1.,1.)
            p['bias']=p['bias']+body_shift.clamp(-.013,.013)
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
            # Compare present IMU rates with a causal filtered estimate.
            # Sudden alternating rates can otherwise feed back through the
            # yaw servo, hip correction and wheel request simultaneously.
            # Keep observation, odometry and tilt checks unfiltered.
            shf=lambda k:p['shock_'+k]
            sh_live=(shf('enable')>.5)&feedback&active&marked
            sh_live=sh_live&(progress>=.074)&(progress<.9999)&(wz>.034)&(wz<.066)
            sh_live=sh_live&((vx.abs()+vy.abs())<.0005)&(r.abs()+pitch.abs()<.099)
            sh_upper=torch.floor(prev[:,:12]*(LEG_GRID*.25))/LEG_GRID
            sh_valid,sh_packet=self.read_turn(sh_upper,self.shock_digits)
            sh_code=((sh_packet+1.)*32767.5).round()
            sh_top=torch.floor(sh_code*(1./256.))
            sh_bottom=sh_code-256.*sh_top
            sh_omega0=wz+(sh_bottom-128.)*.005
            sh_wx0=(sh_top-128.)*.005
            sh_last_omega=torch.where(sh_valid,sh_omega0,omega)
            sh_last_roll=torch.where(sh_valid,sh_wx0,wx)
            sh_do=(omega-sh_last_omega).clamp(-1.16,1.16)
            sh_dr=(wx-sh_last_roll).clamp(-1.16,1.16)
            sh_rate=sh_last_omega+shf('history')*sh_do
            sh_roll=sh_last_roll+shf('history')*sh_dr
            sh_u=(128.+200.*(sh_rate-wz)).clamp(0.,255.).round()
            sh_v=(128.+200.*sh_roll).clamp(0.,255.).round()
            sh_value=(sh_u+256.*sh_v)/32767.5-1.
            sh_intensity=sh_do.abs()+shf('cross')*sh_dr.abs()
            sh_level=smooth((sh_intensity-shf('floor'))/shf('span'))
            sh_level=shf('minimum')+(1.-shf('minimum'))*sh_level
            sh_begin=smooth((progress-shf('start'))/shf('rise'))
            sh_stop=smooth((progress-shf('end'))/shf('fall'))
            sh_scale=sh_live.float()*sh_level*sh_begin*(1.-sh_stop)
            sh_scale=sh_scale*smooth((.099-r.abs()-pitch.abs())/.041)
            sh_scale=sh_scale*smooth((wz-.034)/.01)*smooth((.066-wz)/.01)
            sh_scale=sh_scale*smooth((.0005-vx.abs()-vy.abs())/.0005)
            sh_yaw=sh_scale*sh_do
            sh_cross=sh_scale*sh_dr
            for sh_k in TURN_FILTER_GAINS:
                sh_l,sh_h=CONFIG[sh_k][:2]
                sh_req=(p[sh_k]+shf(sh_k)).clamp(sh_l,sh_h)
                p[sh_k]=p[sh_k]+sh_scale*(sh_req-p[sh_k])
            sh_adjusted=wz-omega+shf('motion')*sh_yaw
            sh_over=(sh_adjusted.abs()-.059).clamp_min(0.)
            sh_adjusted=sh_adjusted-sh_scale*shf('tighten')*sh_adjusted.sign()*sh_over
            turn_error=sh_adjusted.clamp(-.105,.105)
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
                transferring,wz-omega+shf('brace')*sh_yaw,p['transfer_band'],p['transfer_hip'],p['transfer_wheel'])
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
            trimming=((p['trim_roll']>.5)&feedback&(scheduled>.024)&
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
            start=smooth((scheduled-.028)/.016)*smooth((.075-vy)/.016)
            start=start*smooth((.003-vx.abs()-wz.abs())/.003)*lateral_heading.float()
            start=start*smooth((.02-r.square()-pitch.square())/.015)
            start=start*smooth((progress+.012)/(p['depart_arm']+.025))
            start=start*smooth((p['depart_fade']-progress)/.16)

            # Encode deficit only in the finite opening interval. The
            # preceding 20 ms of input cannot be attributed to this command
            # if there is no recognizable history. Reset on an interruption.
            eligible=lateral_heading&(progress<.9999)&(p['depart_i_entry']>.5)
            eligible=eligible&((vx.abs()+wz.abs())<.003)&(scheduled>.028)&(vy<.075)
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

            # Do not read lateral position from the simulator. Entry
            # odometry is based on the previous leg references, sensed
            # joint motion and gyro. The encoded gap resets on a stop.
            entry_side_incline=(-r-p['aid_tilt']).clamp_min(0.)
            entry_estimated_gap=deficit+p['aid_tilt_ratio']*entry_side_incline+p['aid_pitch_ratio']*(pitch.abs()-.009).clamp_min(0.)
            entry_support_gain=smooth((entry_estimated_gap-p['aid_min'])/p['aid_span'])
            entry_support_gain=entry_support_gain*smooth((progress-p['aid_start'])/.195)
            entry_assist_until=p['aid_horizon'].clamp_max(1.)
            entry_support_gain=entry_support_gain*smooth((entry_assist_until-progress)/p['aid_fade'])
            entry_support_gain=entry_support_gain*watch_aid*eligible.float()*active_entry*known.float()
            start=start*(1.-p['aid_trim']*entry_support_gain)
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
            mag=((scheduled.abs()+wz.abs())/.05).clamp(0.,1.12)
            correction=forcing*(step*gait*mag*(.12+.88*entry))
            sway_wave,twist_wave,k_roll,k_pitch,k_diag,balance_wave,drive_wave,steer_wave=correction.split(1,1)
            # Estimate the in-phase component of the measured yaw rate.
            # Each sample uses the preceding wheel phase (the measurement
            # boundary), while the next action uses the current phase.
            cyc=lambda k:p['cyclic_'+k]
            use_cyclic=(cyc('enable')>.5)&feedback&ready&marked&active
            use_cyclic=use_cyclic&(progress>=.9999)&(wz>.034)&(wz<.066)
            use_cyclic=use_cyclic&((vx.abs()+vy.abs())<.0005)&(r.abs()+pitch.abs()<.105)
            turncycle_coded=torch.floor(prev[:,:12]*(LEG_GRID*.25))/LEG_GRID
            turncycle_known_phase,turncycle_phase_history=self.read_turn(turncycle_coded,self.cyclic_digits)
            turncycle_prior=torch.where(turncycle_known_phase,turncycle_phase_history*.155,torch.zeros_like(wz))
            # A soft upper bound prevents fast disturbances from setting
            # the gain for a full stride. Keep the actual IMU inputs intact.
            turncycle_residual=(omega-wz).clamp(-.245,.245)
            turncycle_large=(turncycle_residual.abs()-cyc('high')).clamp_min(0.)
            turncycle_limited=turncycle_residual-turncycle_residual.sign()*cyc('soften')*turncycle_large
            turncycle_part=2.*turncycle_limited*(c+cyc('axis')*s)
            turncycle_estimate=(turncycle_prior+cyc('memory')*(turncycle_part-turncycle_prior)).clamp(-.155,.155)
            turncycle_strength=smooth((turncycle_estimate-cyc('floor'))/cyc('band'))
            turncycle_gain=cyc('minimum')+(1.-cyc('minimum'))*turncycle_strength
            turncycle_authority=use_cyclic.float()*turncycle_gain*smooth((.105-r.abs()-pitch.abs())/.046)
            turncycle_authority=turncycle_authority*smooth((wz-.034)/.009)*smooth((.066-wz)/.009)
            turncycle_authority=turncycle_authority*smooth((.0005-vx.abs()-vy.abs())/.0005)
            for k in CYCLIC_GAINS:
                low,high=CONFIG[k][:2]
                turncycle_request=(p[k]+cyc(k)).clamp(low,high)
                p[k]=p[k]+turncycle_authority*(turncycle_request-p[k])
            turncycle_wave=lambda k:turncycle_authority*(cyc(k+'_c')*new_c+cyc(k+'_s')*new_s)
            twist_wave=twist_wave+turncycle_wave('twist').clamp(-.012,.012)
            sway_wave=sway_wave+turncycle_wave('sway').clamp(-.009,.009)
            steer_wave=steer_wave+turncycle_wave('steer').clamp(-.43,.43)
            drive_wave=drive_wave+turncycle_wave('drive').clamp(-.18,.18)
            k_roll=k_roll+turncycle_wave('fold').clamp(-.009,.009)
            balance_wave=balance_wave+turncycle_wave('lean').clamp(-.009,.009)
            wz_cmd=wz_cmd+turncycle_wave('track').clamp(-.057,.057)
            # Apply only to nearly level lateral travel. The smaller DDS
            # interpretation remains on the previously validated gait.
            band=smooth((scheduled-.026)/.018)*smooth((.089-vy)/.024)
            band=band*smooth((.014-vx.abs()-wz.abs())/.012)
            band=band*smooth((.122-r.abs()-pitch.abs())/.051)
            band=band*lateral_heading.float()
            early=band*smooth(progress/.052)*smooth((1.-progress)/.096)
            at=progress*LAT_GRID
            abscissa=torch.arange(LAT_GRID+1,dtype=torch.float32,device=at.device)
            distance=(at-abscissa[None,:]).abs()
            # Normalized cardinal cubic B-splines are C2 at every join.
            kernel=((2.-distance).clamp_min(0.).pow(3)-4.*(1.-distance).clamp_min(0.).pow(3))/6.
            start_at=LAT_BEGIN
            end_at=start_at+(LAT_GRID+1)*len(LAT_BLOCKS)
            knots=parameters[:,start_at:end_at].reshape(-1,len(LAT_BLOCKS),LAT_GRID+1)
            changes=(kernel[:,None,:]*knots).sum(2)*early
            glide,spin,drive_bias,steer_bias,tilt_bias=changes.split(1,1)
            # Adjust the step before inverse kinematics. A narrower
            # stance can delay lateral travel during the first exchanges.
            # Limit how much it can alter the reference and keep the
            # existing downstream torque and joint slew constraints.
            s_ref=smooth(progress)
            s_width=p['stepin_center']+p['stepin_range']*s_ref
            s_width=s_width+p['stepin_shape']*(4.*s_ref*(1.-s_ref))
            s_error=((narrowed-s_width)/p['stepin_band']).clamp(-1.,1.)
            entry_ramp=smooth(progress/.055)*smooth((p['stepin_limit']-progress)/p['stepin_ramp'])
            entry_allowed=active_entry*band*entry_ramp*(1.-p['stepin_tilt']*risk)
            entry_allowed=entry_allowed*(1.-p['stepin_watch']*watch_strength)
            turn_margin=smooth((next_heading.abs()*theta_limit-.019)/.025)
            entry_amount=entry_allowed*(1.-p['stepin_head']*turn_margin)*p['stepin_gain']
            common_table=parameters[:,STEPIN_INITIAL:STEPIN_MIDDLE].reshape(-1,len(STEPIN_FIELDS),LAT_GRID+1)
            stance_table=parameters[:,STEPIN_MIDDLE:STEPIN_END].reshape(-1,len(STEPIN_FIELDS),LAT_GRID+1)
            entry_shape=(common_table+stance_table*s_error.unsqueeze(1))*kernel[:,None,:]
            opening_action=entry_shape.sum(2).clamp(-1.,1.)*entry_amount
            side_speed,shift_leg,steer_leg,opening_width,swing_time,step_lift,step_extension,step_load,step_yaw=opening_action.split(1,1)
            vy_cmd=vy_cmd+.024*side_speed
            glide=glide+.014*shift_leg
            spin=spin+.009*steer_leg
            p['hip']=p['hip']+.011*opening_width
            p['swing']=p['swing']+.047*swing_time
            p['lift']=p['lift']+.00185*step_lift
            p['extend']=p['extend']+.0023*step_extension
            p['load']=p['load']+.045*step_load
            wz_cmd=wz_cmd+.027*step_yaw
            # Apply a small cubic correction during the first few stance
            # transfers. The spline and its first derivative fade to zero.
            coordinate=progress*((ENTRY_KNOTS-1)/ENTRY_END)
            centers=torch.arange(ENTRY_KNOTS,dtype=torch.float32,device=progress.device)
            distance=(coordinate-centers[None]).abs()
            curve=((2.-distance).clamp_min(0.).pow(3)-4.*(1.-distance).clamp_min(0.).pow(3))/6.
            coefs=parameters[:,ENTRY_START:ENTRY_STOP].reshape(-1,len(ENTRY_LIMITS),ENTRY_KNOTS)
            release=smooth((ENTRY_END-progress)/.085)*smooth(progress/.024)
            difficulty=(wx.abs()-.126).clamp_min(0.)*.044+(r.abs()-p['begin_tilt']).clamp_min(0.)
            difficulty=difficulty+(next_heading.abs()*theta_limit-.014).clamp_min(0.)
            relief=1.-p['begin_feedback']*smooth(difficulty/p['begin_width'])
            authority=band*active_entry*watch_entry*p['begin_mix']*release*relief
            changes=(curve[:,None,:]*coefs).sum(2)*authority
            lateral,yaw_bias,lean_bias,pair_bias,slide_bias,turn_bias,front_bias,press_bias=changes.split(1,1)
            glide=glide+lateral.clamp(-.019,.019)
            spin=spin+yaw_bias.clamp(-.015,.015)
            drive_bias=drive_bias+slide_bias.clamp(-.24,.24)
            steer_bias=steer_bias+turn_bias.clamp(-.22,.22)

            # A common correction after a support change can damp speed
            # ripple. No world velocity, yaw truth or contact input.
            extension=band*smooth(progress/.16)
            side_slip=(vy-odom).clamp(-.095,.095)

            # Cross-fade before the endpoint. Additional feedback uses
            # the onboard integral and body IMU only. No global pose.
            travel=smooth((progress-p['cruise_start'])/
                          torch.minimum(p['cruise_span'],1.-p['cruise_start']))
            u_gain=p['lat_damping']+travel*p['cruise_damping']
            r_gain=p['lat_roll']+travel*p['cruise_roll']
            a_gain=p['lat_heading']+travel*p['cruise_heading']
            w_gain=p['lat_rate']+travel*p['cruise_rate']
            large=smooth(((next_heading*theta_limit).abs()-.012)/.044)
            a_gain=a_gain*(1.-large*travel*p['cruise_compress'])
            trim_y=(u_gain*side_slip+r_gain*wx.clamp(-.35,.35)).clamp(-.008,.008)
            glide=glide+extension*trim_y
            assist_yaw=(a_gain*next_heading*theta_limit+
                        w_gain*aim.clamp(-.32,.32)).clamp(-.009,.009)
            spin=spin+extension*assist_yaw
            vy_cmd=vy_cmd+early*p['lat_extend']*side_slip
            steer_bias=steer_bias+early*p['lat_steer']*aim.clamp(-.16,.16)
            vy_cmd=vy_cmd+extension*travel*(p['cruise_stroke']*side_slip).clamp(-.018,.018)
            steer_bias=steer_bias+extension*travel*(p['cruise_turn']*aim).clamp(-.18,.18)

            # Normal cruise has a dead band. On disturbed ground, a yaw
            # excursion accompanied by sustained left support can pin a
            # wheel during swing. Reduce the opposing yaw stroke, then
            # redistribute load and give the loaded pair more clearance.
            # Use no global heading or measured force input.
            angle=next_heading*theta_limit
            opposite=smooth((angle-p['relief_enter'])/p['relief_width'])
            overshoot=smooth((-angle-p['relief_enter'])/p['relief_width'])
            lopsided=smooth((-r-.018)/.024)
            edge=overshoot+p['relief_other']*opposite
            weight=edge+(1.-edge)*p['relief_roll']*lopsided
            rescue=band*ready.float()*weight
            p['load']=p['load']+rescue*p['relief_weight']
            p['clear_transfer']=p['clear_transfer']+rescue*p['relief_diagonal']
            p['clear_fl']=p['clear_fl']+rescue*p['relief_front']
            p['clear_hl']=p['clear_hl']+rescue*p['relief_rear']
            p['clear_fr']=p['clear_fr']+rescue*p['relief_right']
            p['clear_hr']=p['clear_hr']+rescue*p['relief_right']
            p['clear_time_hl']=p['clear_time_hl']+rescue*p['relief_delay']
            p['swing']=p['swing']+rescue*p['relief_swing']
            p['lead']=p['lead']+rescue*p['relief_support']
            vy_cmd=vy_cmd+rescue*p['relief_step']
            wz_cmd=wz_cmd+rescue*(p['relief_yaw']*wz_cmd+p['relief_rate']*aim).clamp(-.13,.13)
            glide=glide+rescue*(p['relief_clear']+p['relief_roll_rate']*wx.clamp(-.4,.4))
            spin=spin+rescue*p['relief_spin']
            # The entry correction peaks as the legs approach their
            # established lateral spacing. It ends before steady gait.
            opening=smooth((progress-p['onset_begin'])/.14)
            closing=smooth((p['onset_close']-progress)/.124)
            demand=angle+p['onset_roll_bias']*(-r-.014).clamp_min(0.)
            pushed=smooth((demand-p['onset_error'])/p['onset_band'])
            back=smooth((-angle-p['onset_error'])/p['onset_band'])
            urge=pushed+(1.-pushed)*p['onset_fall']*back
            ramp=opening*closing*active_entry*band*(~ready).float()*urge
            p['load']=p['load']+ramp*p['onset_brace']
            p['lead']=p['lead']+ramp*p['onset_support']
            p['swing']=p['swing']+ramp*p['onset_stride']
            p['lift']=p['lift']+ramp*p['onset_clearance']
            p['clear_transfer']=p['clear_transfer']+ramp*p['onset_balance']
            p['clear_fl']=p['clear_fl']+ramp*p['onset_lift_f']
            p['clear_hl']=p['clear_hl']+ramp*p['onset_lift_b']
            p['clear_fr']=p['clear_fr']+ramp*p['onset_lift_r']
            p['clear_hr']=p['clear_hr']+ramp*p['onset_lift_r']
            vy_cmd=vy_cmd+ramp*(p['onset_side']+p['onset_give']*side_slip).clamp(-.036,.055)
            wz_cmd=wz_cmd+ramp*(p['onset_relax']*wz_cmd+p['onset_pass']*aim).clamp(-.132,.132)
            glide=glide+ramp*(p['onset_camber']+p['onset_rate_bias']*wx.clamp(-.35,.35))
            spin=spin+ramp*p['onset_turn_bias']
            # Couple reduced weight bearing with clearance. The trim
            # applies only to the feedback-triggered departure assistance.
            vy_cmd=vy_cmd+entry_support_gain*(p['aid_extra']+p['aid_fraction']*amount+
                        p['aid_move']*side_slip).clamp(-.062,.057)
            wz_cmd=wz_cmd+entry_support_gain*(p['aid_yaw']*wz_cmd+p['aid_level']*aim).clamp(-.107,.107)
            p['lift']=p['lift']+entry_support_gain*p['aid_lift']
            p['extend']=p['extend']+entry_support_gain*p['aid_extend']
            p['load']=p['load']+entry_support_gain*p['aid_overlap']
            p['lead']=p['lead']+entry_support_gain*p['aid_phase']
            p['width']=p['width']+entry_support_gain*p['aid_width']
            p['swing']=p['swing']+entry_support_gain*p['aid_interval']
            p['clear_fl']=p['clear_fl']+entry_support_gain*p['aid_toe']
            p['clear_hl']=p['clear_hl']+entry_support_gain*p['aid_rear']
            p['clear_fr']=p['clear_fr']+entry_support_gain*p['aid_side']
            p['clear_hr']=p['clear_hr']+entry_support_gain*p['aid_side']
            glide=glide+entry_support_gain*(p['aid_reach']+p['aid_slip']*side_slip+
                        p['aid_roll']*wx.clamp(-.39,.39)).clamp(-.031,.031)
            spin=spin+entry_support_gain*p['aid_twist']
            lean_bias=lean_bias+entry_support_gain*p['aid_vertical']

            # Use the previously filtered IMU/odometry residual only.
            # No unobserved tilt, friction, path or contact forces.
            rough_ramp=smooth((watch_next-p['terrain_begin'])/p['terrain_span'])
            rough_active=band*active_entry*ready.float()*watch_enable.float()
            deviation=angle.abs()+p['stabilizer_velocity']*aim.abs().clamp_max(.34)
            intervene=smooth((deviation-p['stabilizer_floor'])/p['stabilizer_width'])
            intervene=intervene*rough_active*p['stabilizer_enable']
            sign=(angle/.024).clamp(-1.,1.)
            sym=(1.+p['stabilizer_skew']*sign).clamp(.16,1.72)
            steer_level=sym*intervene
            yaw_now=aim.clamp(-.26,.26)
            residual_rate=p['stabilizer_rate']*yaw_now+p['stabilizer_angle']*angle
            residual_rate=residual_rate+p['stabilizer_gain']*wz_cmd
            wz_cmd=wz_cmd+steer_level*residual_rate.clamp(-.148,.148)
            twist=p['stabilizer_front']*yaw_now+p['stabilizer_twist']*angle
            spin=spin+steer_level*twist.clamp(-.009,.009)
            target=p['stabilizer_wheel']*yaw_now+p['stabilizer_moment']*angle
            steer_bias=steer_bias+steer_level*target.clamp(-.193,.193)
            vy_cmd=vy_cmd+intervene*p['stabilizer_step']
            p['bias']=p['bias']+intervene*(p['stabilizer_lean']+sign*p['stabilizer_bias'])
            p['lift']=p['lift']+intervene*p['stabilizer_lift']
            p['load']=p['load']+intervene*p['stabilizer_support']
            p['clear_transfer']=p['clear_transfer']+sign*intervene*p['stabilizer_unload']
            # Relieve the periodic term smoothly before it acquires a
            # persistent yaw bias. The unmodified lateral response is a
            # fallback, including when no valid motion state is observed.
            guide_offaxis=angle.abs()+p['guide_speed']*aim.abs().clamp_max(.31)
            guide_change=smooth((guide_offaxis-p['guide_start'])/p['guide_span'])
            guide_change=guide_change*torch.where(angle>=0.,torch.ones_like(angle),p['guide_other'])
            guide_slope_warning=smooth((r.abs()+.47*pitch.abs()-.008)/.016)
            guide_change=(guide_change+(1.-guide_change)*guide_slope_warning*p['guide_tilt']).clamp(0.,1.)
            guide_shaking=smooth((watch_next-p['guide_floor'])/p['guide_width'])
            guide_assist=guide_shaking*rough_active
            guide_direction=guide_assist*guide_change
            guide_oriented=angle.clamp(-.095,.095)
            guide_turn_extra=p['guide_yaw']*guide_oriented+p['guide_rate']*aim.clamp(-.27,.27)
            wz_cmd=wz_cmd+guide_direction*guide_turn_extra.clamp(-.096,.096)
            spin=spin+guide_direction*(p['guide_twist']*guide_oriented).clamp(-.0064,.0064)
            steer_bias=steer_bias+guide_direction*(p['guide_wheel']*guide_oriented).clamp(-.18,.18)
            p['clear_fl']=p['clear_fl']+guide_assist*p['guide_front']
            # The abduction residual is in torque units before averaging.
            # Sign consistency between both left legs distinguishes
            # persistent resistance from a single foot strike.
            previous_gap=(.125*obs[:,41:53:3]-obs[:,9:21:3]-.5*obs[:,25:37:3])*80.
            along=previous_gap[:,:1]+previous_gap[:,2:3]
            carried=smooth((along-p['carryover_floor'])/p['carryover_width'])
            pressure_ratio=p['carryover_friction']
            carry_watch=smooth((watch_next-p['carryover_minimum'])/p['carryover_window'])
            reinforced=rough_active*smooth((progress-.23)/.56)
            reinforced=reinforced*p['carryover_gain']*carry_watch*(1.-pressure_ratio+pressure_ratio*carried)
            reinforced=reinforced*(1.-p['carryover_fade']*guide_change)
            # Reserve the next binary digit above the disturbance record.
            # This does not perturb the rolling observation or wheel phase.
            previous_bin=torch.floor(prev[:,:12]*(LEG_GRID/32.))
            state_bits=previous_bin-2.*torch.floor(previous_bin*.5)
            token=(state_bits*self.watch_units).sum(1,True)-3072.
            remembered=watch_valid&(token>=0.)&(token<=511.)
            touching=watch_next>=p['surface_quiet']
            settled=ready&(progress>=.9999)
            prepare_wide=(p['resist_gate']>0.)&(progress>p['resist_entry'])
            settled=settled|prepare_wide
            estimating=watch_enable&(p['surface_filter']>0.)&settled&(remembered|touching)
            last_load=torch.where(remembered,token*(7./511.),torch.ones_like(token)*1.84)
            both=previous_gap.abs().sum(1,True)-6.08
            left=along.clamp(-3.7,8.7)
            sense=left+p['surface_both']*(both.clamp(-3.7,9.4)-left)
            estimate=(last_load+p['surface_rate']*(sense-last_load)).clamp(0.,7.)
            # Watch intensity alone may spike after a delayed frame.
            # Estimate persistent resistance independently and crossfade
            # over both signals. Limit authority during a heading change.
            partial=smooth((estimate-p['stability_load'])/p['stability_span'])
            partial=partial*estimating.float()
            alive=smooth((progress-p['stability_onset'])/p['stability_rise'])
            alert=smooth((watch_next-p['stability_floor'])/p['stability_width'])
            relay=alive*alert*p['stability_gain']*(1.-p['stability_angle']*guide_change)
            harder=partial*relay
            softer=relay-harder
            def adjust_effort(a,b):
                return 1.+softer*(p[a]-1.)+harder*(p[b]-1.)
            watch_cycle=1.-p['watch_periodic']*watch_strength*adjust_effort('stability_cycle','stability_keep')
            retain_cycle=adjust_effort('stability_period','stability_flow')
            retain_turn=adjust_effort('stability_turn','stability_guide')
            for part in ('finish','stride','forestep'):
                p[part+'_watch']=p[part+'_watch']*retain_cycle
                p[part+'_rough']=p[part+'_rough']*retain_turn
            p['ripple_weight']=p['ripple_weight']*adjust_effort('stability_soft','stability_strong')
            transfer_level=smooth((estimate-p['surface_center'])/p['surface_band'])
            contact_weight=p['resist_gate']*transfer_level*estimating.float()*band*active_entry
            soft_load=smooth((progress-p['resist_entry'])/p['resist_span'])
            soft_load=soft_load*(1.-p['resist_rough']*guide_change)
            near_lip=smooth((pitch.abs()-.031)/p['resist_stop'])
            load_trim=contact_weight*soft_load*(1.-near_lip)
            resistance_factor=load_trim/(1.+p['resist_free']*load_trim)
            p['angle_fl']=p['angle_fl']+resistance_factor*p['resist_front']
            p['angle_hl']=p['angle_hl']+resistance_factor*p['resist_rear']
            p['angle_fr']=p['angle_fr']+resistance_factor*p['resist_right']
            p['angle_hr']=p['angle_hr']+resistance_factor*p['resist_other']
            p['sag']=p['sag']+resistance_factor*p['resist_sag']
            p['load']=p['load']+resistance_factor*p['resist_support']
            p['height']=p['height']+resistance_factor*p['resist_height']
            p['shift_f']=p['shift_f']+resistance_factor*p['resist_pitch']
            glide=glide+resistance_factor*p['resist_bias']
            light=transfer_level*estimating.float()*rough_active*p['surface_filter']
            light=light*(1.-p['surface_saturation']*guide_change)
            reinforcement=light*p['carryover_gain']*smooth((progress-.59)/.41)
            reinforced=reinforced+p['surface_filter']*(reinforcement-reinforced)
            p['shift']=p['shift']+reinforcement*p['surface_heading']
            p['roll_k']=p['roll_k']+reinforcement*p['surface_hip']
            glide=glide+reinforcement*p['surface_arm']
            p['hip']=p['hip']+reinforced*p['carryover_spread']
            p['bias']=p['bias']+reinforced*p['carryover_body']
            p['load']=p['load']+reinforced*p['carryover_load']
            p['clear_transfer']=p['clear_transfer']+reinforced*p['carryover_diagonal']
            p['clear_fl']=p['clear_fl']+reinforced*p['carryover_lift']
            p['clear_fr']=p['clear_fr']+reinforced*p['carryover_fore']
            p['shift_f']=p['shift_f']+reinforced*p['carryover_cycle']
            retain_response=1.-p['guide_fade']*guide_change
            rough_gate=rough_ramp*p['terrain_blend']*rough_active
            rough_gate=rough_gate*smooth((progress-.76)/.23)
            rough_slip=(energy-p['trust_center']).clamp(-.034,.034)
            rough_stroke=(p['terrain_step']+p['terrain_track']*side_slip
                          +p['terrain_retain']*retained).clamp(-.029,.036)
            vy_cmd=vy_cmd+rough_gate*rough_stroke
            rough_steer=(p['terrain_yaw']*wz_cmd+p['terrain_rate']*aim+
                         p['terrain_heading']*angle).clamp(-.10,.10)
            wz_cmd=wz_cmd+rough_gate*rough_steer
            rough_glide=p['terrain_glide']+p['terrain_speed']*side_slip
            rough_glide=rough_glide+p['terrain_roll_rate']*wx.clamp(-.32,.32)
            glide=glide+rough_gate*rough_glide.clamp(-.012,.012)
            spin=spin+rough_gate*(p['terrain_spin']+p['terrain_govern']*rough_slip).clamp(-.012,.012)
            lean_bias=lean_bias+rough_gate*p['terrain_lean']
            p['clear_press']=p['clear_press']+rough_gate*p['terrain_touch']
            p['clear_transfer']=p['clear_transfer']+rough_gate*p['terrain_diagonal']
            p['shift']=p['shift']+rough_gate*p['terrain_phase']
            p['shift_f']=p['shift_f']+rough_gate*p['terrain_stance']
            p['roll_k']=p['roll_k']+rough_gate*p['terrain_roll']
            for rough_tune in ('lift','extend','load','lead','width','swing'):
                p[rough_tune]=p[rough_tune]+rough_gate*p['terrain_'+rough_tune]
            for rough_toe in ('fl','fr','hl','hr'):
                p['clear_'+rough_toe]=p['clear_'+rough_toe]+rough_gate*p['terrain_'+rough_toe]



            # Use only the SDK observation, phase and a causal contact
            # residual. The two filters already run in the baseline.
            # Distribute load toward the leaning side and retime swing.
            balance=lambda k:p['payload_'+k]
            force_gate=smooth((watch_next-balance('floor'))/balance('span'))
            tilt_now=(-r-balance('velocity')*wx)
            tilted=smooth((tilt_now-balance('roll'))/balance('roll_width'))
            low_support=smooth((estimate-balance('threshold'))/balance('limit'))
            authority=band*active_entry*balance('enable')*watch_enable.float()*force_gate
            authority=authority*smooth((progress-balance('start'))/balance('span_t'))
            authority=authority*(balance('standing')+(1.-balance('standing'))*tilted)
            authority=authority*(1.-balance('pressure')*(1.-low_support))
            # The phase is provided by the original low-speed gait.
            mod=1.+balance('steady')*(1.-progress)+balance('cycle')*new_c+balance('shift')*new_s
            level=authority*mod.clamp(.14,1.26)
            p['load']=p['load']+level*balance('force')
            p['bias']=p['bias']+level*balance('bias')
            p['hip']=p['hip']+level*balance('camber')
            p['shift']=p['shift']+level*balance('phase')
            p['swing']=p['swing']+level*balance('interval')
            p['lift']=p['lift']+level*balance('lift')
            p['extend']=p['extend']+level*balance('leg')
            p['sag']=p['sag']+level*balance('sag')
            p['roll_d']=p['roll_d']+level*balance('rate')
            p['clear_transfer']=p['clear_transfer']+level*balance('support')
            p['roll_k']=p['roll_k']+level*balance('drive')
            p['shift_f']=p['shift_f']+level*balance('dx')
            vy_cmd=vy_cmd+level*balance('step')
            wz_cmd=wz_cmd+level*balance('yaw')
            spin=spin+level*balance('twist')
            lean_bias=lean_bias+level*balance('lean')
            glide=glide+level*balance('velocity_bias')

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

            # Use the identical offset at the three centered-difference
            # samples. A cubic in squared phase is C2 at the edge.
            timing=torch.cat([p['clear_time_'+j] for j in SIDE_LIFT],1)
            height_delta=torch.cat([p['clear_'+j] for j in SIDE_LIFT],1)
            phase_delta=t-timing.unsqueeze(1)
            phase_delta=phase_delta-torch.floor(phase_delta+.5)
            ratio_clear=2.*phase_delta/p['clear_span'].unsqueeze(1)
            reach=(1.-ratio_clear.square()).clamp_min(0.).pow(3)
            begin=smooth((progress-.08)/.91)
            transfer=band*gait*(begin+(1.-begin)*p['clear_prepare'])
            h=h-reach*(transfer*height_delta).unsqueeze(1)
            h=h+(transfer*p['clear_press']*(support-.5)).unsqueeze(1)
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
            # The in-phase, opposed and diagonal components are independent.
            # Feed positions from all three time samples into the learned
            # inverse model so its rate and acceleration estimates reflect
            # the changed reference as well.
            path_c=torch.cat([(arg*(j*.5)).cos() for j in range(1,7)],dim=2)
            path_s=torch.cat([(arg*(j*.5)).sin() for j in range(1,7)],dim=2)
            path_basis=torch.stack([path_c,path_s],3).flatten(2)
            path_coeff=parameters[:,SHAPE_START:SHAPE_STOP].reshape(-1,len(SHAPE_FIELDS),len(SHAPE_TERMS))
            path_sample=torch.matmul(path_basis,path_coeff.transpose(1,2))
            path_fade=smooth((progress-p['path_warm'])/(1.-p['path_warm']).clamp_min(.065))
            path_trust=1.-p['path_gate']*(1.-watch_cycle)
            path_extra=(1.-p['path_limit']*risk)*path_trust
            path_scale=path_fade*active_entry*band*p['path_gain']*path_extra
            path_change=path_sample*path_scale.unsqueeze(1)
            # This condition is a function of filtered proprioception.
            # Keep the nominal trajectory when the response is quiet.
            phase_model=parameters[:,RIPPLE_START:RIPPLE_END].reshape(-1,len(SHAPE_FIELDS),len(SHAPE_TERMS))
            extra_sample=torch.matmul(path_basis,phase_model.transpose(1,2))
            offset=(p['ripple_bias']*(-r/.026).clamp(-1.,1.))
            disturbed=smooth((watch_next+offset-p['ripple_limit'])/p['ripple_span'])
            receding=smooth((watch_old-watch_next)/p['ripple_response'])
            strength=disturbed*(1.-p['ripple_fall']*receding)*rough_active
            strength=strength*p['ripple_weight']*smooth((progress-.77)/.225)*retain_response
            path_change=path_change+extra_sample*strength.unsqueeze(1)
            path_y,path_w,path_spread,path_pair,path_height,path_roll,path_pitch,path_diag,path_center,path_reach=path_change.split(1,2)
            path_side=S.unsqueeze(1)
            path_front=F.unsqueeze(1)
            path_cross=D.unsqueeze(1)
            path_unload=1.+(p['path_load']*(support-.5)).unsqueeze(1)
            path_delta=path_side*path_y+path_cross*path_w+path_spread+path_front*path_pair
            path_h=path_height+path_side*path_roll+path_front*path_pitch+path_cross*path_diag
            a=a+(path_unload*path_delta).clamp(-.0095,.0095)
            h=h+path_h.clamp(-.0021,.0021)

        # Two 0.18 m links, 0.081 m wheel and 18.5 mm half-width.
        projected=((h-.142291*a.sin())/a.cos()-.081)/.36
        z0=((p['height']-.142291*a0.sin())/a0.cos()-.081)/.36
        mid0=p['pitch']
        k0=2.*torch.acos((z0/mid0.cos()).clamp(.81,.996))
        k=2.*torch.acos((projected/mid0.cos().unsqueeze(1)).clamp(.81,.996))
        mid=mid0.unsqueeze(1)+p['move'].unsqueeze(1)*(k-k0.unsqueeze(1))
        if self.adaptive:
            mid=mid+(path_center+path_front*path_reach).clamp(-.005,.005)

        k=2.*torch.acos((projected/mid.cos()).clamp(.81,.996))
        # Body balance through load transfer. Forces are clipped to avoid
        # extrapolating beyond the sampled contact range of the learned prior.
        load=(18.987425*9.81*.5)*support*(1.+S*p['load'])
        if self.adaptive:

            # Shift only the timing and distribution of support. The
            # measured roll cue is capped. No contact oracle at inference.
            cue=transfer*((r+.011)*p['clear_roll']).clamp(-.009,.009)
            load=load+(18.987425*9.81*.5)*support*(
                transfer*(p['clear_force']*S+p['clear_transfer']*D)+S*cue)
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
        if self.adaptive:
            # Above the soft knee taper the incremental yaw feedback.
            # Retain the original observation for all other paths.
            excess_yaw=(yaw_error.abs()-p['exchange_cap']).clamp_min(0.)
            clipped_yaw=excess_yaw*excess_yaw/(excess_yaw+p['exchange_span'])
            yaw_error=yaw_error-turning_window*p['exchange_soften']*yaw_error.sign()*clipped_yaw
            abd=abd+p['roll_d']*(shf('roll')*sh_cross)
            sh_hip=(yaw_error+shf('hip')*sh_yaw).clamp(-.65,.65)
            yaw_error=(yaw_error+shf('wheel')*sh_yaw).clamp(-.65,.65)
        else:
            sh_hip=yaw_error
        abd=abd+F*p['yaw_d']*sh_hip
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
            abd=abd+glide+F*spin
            # Smooth bounded changes to hip abduction and knee flexion.
            # Symmetric and opposing modes keep the rear and front pair
            # adjustable without reading a future state or contact forces.
            phase4=torch.cat([harmonics,c2*c2-s2*s2,2.*c2*s2],1)
            mat=parameters[:,CADENCE_BEGIN:CADENCE_END].reshape(-1,len(CADENCE_FIELDS),len(CADENCE_FREQ))
            delta=(mat*phase4[:,None,:]).sum(2)
            upper=torch.minimum(p['cadence_span'],1.-p['cadence_early'])
            start=smooth((progress-p['cadence_early'])/upper)
            quiet=smooth(((angle.abs()+.3*r.abs())-.027)/.049)
            ramp=band*active_entry*watch_cycle*start*(1.-p['cadence_gate']*quiet)
            drift,turn,lateral,fold,tilt,common=(delta*ramp).split(1,1)
            more=1.+p['cadence_load']*(support-.5)
            damp=(p['cadence_odom']*side_slip+p['cadence_imu']*wx).clamp(-.005,.005)
            abd=abd+((drift+ramp*damp)*more+F*turn+S*lateral).clamp(-.016,.016)
            bend=(D*fold+S*tilt+common).clamp(-.012,.012)
            flex=flex+bend
            # A cubic curve transfers the load across the initial contacts.
            # It sees the ordinary entry phase and inertial observations only.
            exchange_phase=(progress-.433)/.567
            knot_position=exchange_phase*(EXCHANGE_KNOTS-1)
            locations=torch.arange(EXCHANGE_KNOTS,dtype=torch.float32,device=progress.device)
            gaps=(knot_position-locations[None,:]).abs()
            weight_curve=((2.-gaps).clamp_min(0.).pow(3)-4.*(1.-gaps).clamp_min(0.).pow(3))/6.
            coeff_curve=parameters[:,EXCHANGE_START:EXCHANGE_END].reshape(-1,len(EXCHANGE_FIELDS),EXCHANGE_KNOTS)
            envelope_curve=smooth(exchange_phase/.16)*smooth((1.-exchange_phase)/.13)
            early_gain=envelope_curve*active_entry*band*watch_entry*p['exchange_bias']
            early_gain=early_gain*(1.-p['exchange_rough']*guide_shaking)
            terms=(coeff_curve*weight_curve[:,None,:]).sum(2)*early_gain
            move_y,move_yaw,move_width,move_roll,move_diag,move_x,move_z,move_d=terms.split(1,1)
            under_load=move_y+move_yaw*F+move_width*S+move_d*wx.clamp(-.27,.27)
            abd=abd+under_load.clamp(-.017,.017)
            change_height=S*move_roll+D*move_diag+F*move_x+move_z
            flex=flex+change_height.clamp(-.013,.013)

            # Correct the velocity loss during alternate diagonal unloading.
            # Phase is cyclic. The measured pressure can persist through
            # the first few steps at full height. Do not extend the clock.
            close_nodes=torch.arange(FINISH_KNOTS,dtype=torch.float32,device=phase.device)
            close_distance=phase-close_nodes[None,:]*(1./FINISH_KNOTS)
            near_knot=(close_distance-torch.floor(close_distance+.5)).abs()*FINISH_KNOTS
            curve=((2.-near_knot).clamp_min(0.).pow(3)-4.*(1.-near_knot).clamp_min(0.).pow(3))/6.
            table=parameters[:,FINISH_START:FINISH_END].reshape(-1,len(FINISH_FIELDS),FINISH_KNOTS)
            press_now=smooth((estimate-p['finish_level'])/p['finish_width'])*estimating.float()
            sustain=p['finish_flat']+(1.-p['finish_flat'])*press_now
            finish_condition=active_entry*band*smooth((progress-p['finish_onset'])/p['finish_ramp'])
            finish_condition=finish_condition*(1.-p['finish_watch']*watch_strength)*(1.-p['finish_rough']*guide_change)
            response=(table*curve[:,None,:]).sum(2)*(p['finish_gain']*sustain*finish_condition)
            # Shape stride_gain relative to the current support pair. Fade
            # the residual on high load and during rapid terrain changes.
            stride_gain=active_entry*band*smooth((progress-p['stride_onset'])/p['stride_ramp'])
            stride_gain=stride_gain*(1.-p['stride_watch']*watch_strength)*(1.-p['stride_rough']*guide_change)
            stride_gain=stride_gain*(1.-p['stride_avoid']*press_now)*p['stride_gain']
            row=parameters[:,STRIDE_START:STRIDE_END].reshape(-1,len(FINISH_FIELDS),FINISH_KNOTS)
            response=response+(row*curve[:,None,:]).sum(2)*stride_gain
            # Under high measured load, permit a different contact
            # waveform if the chassis also shows a sustained disturbance.
            # This uses neither the simulated tire geometry nor a timer
            # beyond the existing command-entry and phase observations.
            traction=smooth((estimate-p['traction_load'])/p['traction_span'])*estimating.float()
            shake=smooth((watch_next-p['traction_motion'])/p['traction_window'])
            wake_drive=smooth((progress-p['traction_onset'])/p['traction_ramp'])
            gain_c=active_entry*band*traction*wake_drive
            gain_c=gain_c*(p['traction_quiet']+(1.-p['traction_quiet'])*shake)
            gain_c=gain_c*p['traction_gain']*(1.-p['traction_tilt']*guide_change)
            tire=parameters[:,TRACTION_START:TRACTION_END].reshape(-1,len(FINISH_FIELDS),FINISH_KNOTS)
            response=response+(tire*curve[:,None,:]).sum(2)*gain_c
            # Apply the forecast upstream of the original constraints. The
            # motion predictor sees neither the packet schedule nor terrain
            # geometry. Resolve short and sustained velocity errors separately.
            servo_forecast=self.motion_forecast(obs)
            servo_quick,servo_soon,servo_longer,servo_forward,servo_spin,servo_bank,servo_pitch_rate,servo_late,servo_turning,servo_rollout=servo_forecast.split(1,dim=1)
            servo_deficit=(-servo_soon/.032-.37).clamp_min(0.)
            servo_excess=(servo_soon/.032-.37).clamp_min(0.)
            servo_signals=torch.cat([servo_quick/.045,servo_soon/.034,servo_longer/.027,servo_forward/.021,servo_spin/.064,
                 servo_bank/.091,servo_pitch_rate/.081,servo_late/.035,servo_turning/.048,servo_rollout/.021,
                 new_c*servo_soon/.032,new_s*servo_soon/.032,c2*servo_soon/.032,s2*servo_soon/.032,servo_deficit,servo_excess],1)
            servo_coeffs=parameters[:,FORECAST_START:FORECAST_END]
            servo_coeffs=servo_coeffs.reshape(-1,len(FORECAST_MODES),len(FORECAST_SIGNALS))
            servo_output=(servo_coeffs*servo_signals.clamp(-2.2,2.2)[:,None,:]).sum(2)
            servo_limit=p['sense_limit']
            servo_output=torch.maximum(-servo_limit,torch.minimum(servo_limit,servo_output))
            servo_floor=p['sense_floor']+.145*(1.-smooth((progress-.79)/.09))
            servo_disturbed=smooth((watch_next-servo_floor)/p['sense_width'])
            servo_error_ratio=.52*servo_soon.abs()/.034+.48*servo_longer.abs()/.027
            servo_trigger=smooth((servo_error_ratio-p['sense_need'])/p['sense_ramp'])
            servo_disturbed=servo_disturbed*(1.-p['sense_sustain']*(1.-servo_trigger))
            servo_under_way=smooth((progress-p['sense_onset'])/p['sense_rise'])
            servo_apply=servo_under_way*active_entry*band*p['sense_gain']*(1.-p['sense_angle']*guide_change)
            servo_apply=servo_apply*(p['sense_quiet']+(1.-p['sense_quiet'])*servo_disturbed)
            servo_limited=servo_output*servo_apply
            # When the onset response is irregular, help the robot pass
            # its weight to the next support pair. The observer uses the
            # same per-tick history as the other contact corrections.
            acquire_p=torch.arange(ACQUIRE_KNOTS,dtype=torch.float32,device=progress.device)
            acquire_x=(progress*(ACQUIRE_KNOTS-1)-acquire_p).abs()
            acquire_w=((2.-acquire_x).clamp_min(0.).pow(3)-4.*(1.-acquire_x).clamp_min(0.).pow(3))/6.
            acquire_curve=parameters[:,ACQUIRE_START:ACQUIRE_TRACK].reshape(-1,len(ACQUIRE_MODES),ACQUIRE_KNOTS)
            acquire_motion=(acquire_curve*acquire_w[:,None,:]).sum(2)
            acquire_state=torch.cat([r/.024,pitch/.023,wx/.117,wy/.097,omega/.091,
                                     (watch_next-watch_old)/.071,new_c,new_s],1).clamp(-1.65,1.65)
            acquire_coeff=parameters[:,ACQUIRE_TRACK:ACQUIRE_END].reshape(-1,len(ACQUIRE_MODES),len(ACQUIRE_SIGNALS))
            acquire_motion=acquire_motion+p['acquire_feedback']*(acquire_coeff*acquire_state[:,None,:]).sum(2)
            acquire_limit=p['acquire_limit']
            acquire_motion=torch.maximum(-acquire_limit,torch.minimum(acquire_limit,acquire_motion))
            edge=p['acquire_early']+(p['acquire_mid']-p['acquire_early'])*smooth((progress-.285)/.121)
            edge=edge+(p['acquire_late']-p['acquire_mid'])*smooth((progress-.594)/.088)
            disturbed_entry=smooth((watch_next-edge)/p['acquire_width'])
            acquire_on=smooth((progress-p['acquire_start'])/p['acquire_edge'])*smooth((1.-progress)/p['acquire_fade'])
            acquire_gain=acquire_on*disturbed_entry*active_entry*band*p['acquire_gain']
            acquire_gain=acquire_gain*(1.-guide_change*p['acquire_slope'])
            servo_limited=servo_limited+acquire_motion*acquire_gain
            # A second short-horizon forecast is specialized to the
            # first two support transfers. Use predicted changes of
            # direction and the measured disturbance to limit authority.
            early_y,early_short,early_long,early_x,early_yaw,early_roll,early_pitch,early_tail,early_spin,early_coast=self.initial_forecast(obs).split(1,dim=1)
            early_gap=early_short/.031
            early_wait=early_long/.023
            early_lack=(-early_wait-.37).clamp_min(0.)
            early_over=(early_wait-.37).clamp_min(0.)
            early_signals=torch.cat([early_y/.044,early_gap,early_wait,
                early_x/.024,early_yaw/.075,early_roll/.125,early_pitch/.103,
                early_tail/.033,early_spin/.065,early_coast/.024,
                early_lack,early_over,omega*early_gap/.086,wx*early_gap/.115,
                new_s*early_gap,new_c*early_gap,c2*early_gap,s2*early_gap,
                new_s*early_lack,new_c*early_over],1)
            early_coeff=parameters[:,EARLY_START:EARLY_END].reshape(-1,len(FORECAST_MODES),len(EARLY_FIELDS))
            early_output=(early_coeff*early_signals[:,None,:].clamp(-2.,2.)).sum(2)
            early_cap=p['tip_cap']
            early_response=torch.maximum(-early_cap,torch.minimum(early_cap,early_output))
            early_plateau=p['tip_floor']+(p['tip_late']-p['tip_floor'])*smooth((progress-.385)/.278)
            early_noise=smooth((watch_next-early_plateau)/p['tip_blend'])
            early_risk=smooth((.61*early_wait.abs()+.39*early_gap.abs()-p['tip_wake'])/.63)
            early_noise=early_noise*(1.-p['tip_request']*(1.-early_risk))
            early_engage=smooth((progress-p['tip_start'])/p['tip_edge'])
            early_engage=early_engage*smooth((p['tip_end']-progress)/p['tip_fade'])
            early_gain=active_entry*band*p['tip_active']*early_engage*(1.-guide_change*p['tip_slope'])
            early_gain=early_gain*(p['tip_extra']+(1.-p['tip_extra'])*early_noise)
            servo_limited=servo_limited+early_gain*early_response
            response=torch.cat([response[:,:7]+servo_limited[:,:7],response[:,7:8]],1)
            lead_extra=servo_limited[:,7:8]+F*servo_limited[:,8:9]+S*servo_limited[:,9:10]
            slide,rot,span_xy,bank_z,diag_z,fore_z,base_z,swivel=response.split(1,1)
            abd=abd+(slide+rot*F+span_xy*S+swivel*wx.clamp(-.29,.29)).clamp(-.016,.016)
            flex=flex+(S*bank_z+D*diag_z+F*fore_z+base_z).clamp(-.011,.011)

            abd=abd+S*transfer*p['clear_stance']*(1.-support)
            flex=flex+S*k_roll+F*k_pitch+D*k_diag
            flex=flex+S*tilt_bias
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
            # Coupled flexion and hip pitch leave the shank midpoint
            # nearly fixed. Limit each requested increment in radians.
            change=change+(S*lean_bias+D*pair_bias+F*front_bias+press_bias).clamp(-.023,.023)
            change=change+(.5-.5*D)*opening*((1.-support)*p['plant_swing']+support*p['plant_support'])
            # Independently bias roll and pitch of the supporting body.
            # Flexion is mirrored in the hind legs by F below.
            change=change+opening*(S*p['onset_fold']+F*p['onset_thigh'])
            abd=abd+opening*(F*p['onset_twist']-p['onset_lean']*r-p['onset_tilt']*wx*.08)
            abd=abd+opening*support*p['onset_unload']*(pos-old[:,:12:3])
            flex=flex+change
            aim_pitch=aim[:,:,1]-.5*change-.5*bend
            # Keep the thigh free to compensate the periodic fore-aft
            # oscillation independently of lateral push and ride height.
            amp_c=active_entry*band*smooth((progress-p['forestep_onset'])/p['forestep_ramp'])
            amp_c=amp_c*(1.-p['forestep_watch']*watch_strength)*(1.-p['forestep_rough']*guide_change)
            amp_c=amp_c*(1.-p['forestep_avoid']*press_now)*p['forestep_gain']
            cycles=parameters[:,FORESTEP_START:FORESTEP_END].reshape(-1,len(FORESTEP_FIELDS),FINISH_KNOTS)
            swing_c=(cycles*curve[:,None,:]).sum(2)*amp_c
            level_c,fore_c,hand_c,cross_c,stance_c,carry_c,rock_c,spring_c=swing_c.split(1,1)
            lead_c=level_c+F*fore_c+S*hand_c+D*cross_c
            lead_c=lead_c+support*(stance_c+F*carry_c)
            lead_c=lead_c+rock_c*wx.clamp(-.23,.23)+spring_c*wy.clamp(-.23,.23)
            aim_pitch=aim_pitch+F*(lead_c+lead_extra).clamp(-.015,.015)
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
            # A pure positive spin starts with the wide standing pose.
            # Vary the common hip angle, counter-rotation, sagittal pitch
            # and the distribution of support while the two diagonals
            # take yaw_over. The spline is C2 and vanishes before steady yaw.
            yaw_local_time=progress*duration
            yaw_at=yaw_local_time/PIVOT_SPACING
            yaw_radius=(yaw_at-self.yaw_centers).abs()
            yaw_bump=(2.-yaw_radius).clamp_min(0.)
            yaw_over=(1.-yaw_radius).clamp_min(0.)
            yaw_cubic=(yaw_bump*yaw_bump*yaw_bump-4.*yaw_over*yaw_over*yaw_over)/6.
            yaw_coeff=parameters[:,PIVOT_BEGIN:PIVOT_END].reshape(-1,len(PIVOT_CHANNELS),PIVOT_GRID)
            yaw_direction=smooth((wz-.022)/.020)*smooth((.078-wz)/.02)
            yaw_direction=yaw_direction*smooth((.003-vx.abs()-vy.abs())/.002)
            yaw_direction=yaw_direction*smooth((.084-pitch.abs()-r.abs())/.038)
            yaw_direction=yaw_direction*smooth((2.23-yaw_local_time)/.26)*smooth((.97-progress)/.085)
            yaw_offset=(yaw_coeff*yaw_cubic[:,None,:]).sum(2)*yaw_direction
            drift0,twist0,open0,cross0,pitch0,steering0,fore0,support0,flex0,bank0,x0,w0=yaw_offset.split(1,1)
            lateral0=(.012*drift0+.012*F*twist0+.009*S*open0+.008*D*cross0).clamp(-.022,.022)
            bend0=F*(.015*D*support0+.011*flex0+.011*S*bank0)
            middle0=.011*pitch0+.009*S*steering0+.009*F*fore0-.5*bend0
            extra0=torch.stack([lateral0,middle0.clamp(-.018,.018),bend0.clamp(-.024,.024)],dim=-1).reshape(-1,12)
            # All changes precede the existing leg and wheel slew limits.
            q_ref=torch.where(yaw_direction>0.,q_ref+extra0,q_ref)
            drive_bias=drive_bias+.142*x0
            steer_bias=steer_bias+.216*w0
            # The gait phase is carried by wheel commands. The short horizon
            # estimator uses only joint, IMU and previous action channels.
            # Blend in during the last quarter of the stance change, while
            # the original controller still has the full transition state.
            cw=smooth((wz-.031)/.012)*smooth((.069-wz)/.012)
            cw=cw*smooth((.003-vx.abs()-vy.abs())/.002)
            cw=cw*smooth((.096-pitch.abs()-r.abs())/.036)
            cw=cw*smooth((progress-.665)/.145)*step*retain.float()
            spin_gap=((wz-omega)/.065).clamp(-1.7,1.7)
            near_gap=(-turn_prediction[:,10:11]).clamp(-1.6,1.6)
            mean_gap=(-turn_prediction[:,11:12]).clamp(-1.5,1.5)
            gap=.43*spin_gap+.57*near_gap
            lack=(gap-.23).clamp(0.,1.17)
            over=(-gap-.36).clamp(0.,1.09)
            lift_c=new_c*new_c-new_s*new_s
            lift_s=2.*new_c*new_s
            limited_lag=(lag/.34).clamp(-1.,1.)
            ending=smooth((progress-.798)/.12)*smooth((1.-progress)/.081)
            state_change=torch.cat([torch.ones_like(gap),spin_gap,near_gap,mean_gap,
                      limited_lag,lack,over,near_gap-spin_gap,new_c,new_s,lift_c,lift_s,
                      gap*new_c,gap*new_s,ending,(wx/.104).clamp(-1.5,1.5)],1)
            gains=parameters[:,RATE_BEGIN:RATE_END].reshape(-1,len(RATE_CHANNELS),len(RATE_FEATURES))
            move=(gains*state_change[:,None,:]).sum(2)*cw
            axle,twist,steer,load_change=move.clamp(-1.65,1.65).split(1,1)
            steer_bias=steer_bias+.118*axle
            hip_x=.0057*F*twist
            bend=.0045*F*D*load_change
            thigh=.0052*S*steer-.5*bend
            rate_adj=torch.stack([hip_x,thigh,bend],dim=-1).reshape(-1,12)
            q_ref=torch.where(cw>0.,q_ref+rate_adj,q_ref)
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
            allowed=step*balance_margin*stage*smooth((scheduled+wz-.021)/.017)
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
            to_step=to_step*smooth((wz+scheduled-.026)/.017)*smooth((.081-wz-vy)/.021)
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
            align=torch.where(carry,align*p['carry_pose'],align)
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
            mean=mean+drive_wave+drive_bias
            mean=mean-p['turn_roll']*help_turn/.081
            turn=turn+steer_wave+steer_bias
            # A positive common wheel correction reduces forward velocity.
            # Keep it upstream of the existing speed and slew-rate limits.
            measured_x=vel_x+obs_cfg('vx_damping')*(vel_long[:,:1]-vel_x)
            forward_error=(measured_x+obs_cfg('bias_x')).clamp(-.021,.021)
            coast=obs_gain*obs_cfg('vx')*forward_error/.081
            mean=mean+coast.clamp(-.18,.18)
            spin_bias=(turn_prediction[:,10:11]*.04*obs_cfg('drive')+
                       turn_prediction[:,11:12]*.029*(1.-obs_cfg('drive')))
            steer_fix=obs_gain*obs_cfg('yaw')*spin_bias*side_radius/.081
            turn=turn-steer_fix.clamp(-.075,.075)
            changing=smooth(diff.abs().amax(1,True)/.022)
            trim=p['drive_steer']+p['drive_entry']*changing+p['narrow_steer']*narrow
            turn=turn+(1.-step)*smooth(vx.abs()/.028)*trim
            turn=turn+glide_early*p['glide_steer_early']+glide_mid*p['glide_steer_mid']
            turn=turn+p['wheel_mix']*(wz_cmd-wz)*side_radius/.081
            entry_turn=p['entry_steer']*(wz-omega+shf('steer')*sh_yaw).clamp(-.12,.12)+p['entry_speed']*turn_request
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

            # Read the exact rounded state used for steering in this tick.
            # Make the positional alignment optional when the marker is used.
            save_roll=carry&trimming
            request=stored+p['carry_keep']*(next_x-stored)
            paired=self.store_roll(raw_legs,coded_trim,request)
            _,encoded=self.recall_roll(paired)
            stored=torch.where(save_roll,encoded,stored)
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
            grade_packet=self.store_roll(result[:,:12],entry_code,incline/.036)
            entry_code=torch.where(incline_mode,grade_packet,entry_code)
            legs=torch.where(eligible,entry_code,legs)

            arc_code=self.retain_turn(result[:,:12],arc_lag/.085,self.arc_pattern)
            legs=torch.where(arc_record,arc_code,legs)

            legs=torch.where(save_roll,paired,legs)
            output=torch.cat([legs,result[:,12:]],1)
            blend=smooth((progress-.69)/.31)
            p['hub_gain']=p['hub_gain']*(1.+blend*(p['hub_tail']-1.))
            relieved=hub_adjust(obs,output,self.scale,p,S)
            soft=soft_pair(obs,relieved,self.scale,p,S,progress)

            result_trimmed=self.paired_trim(obs,soft,self.scale,p,S,progress,band*active_entry*watch_local,risk)
            result_trimmed=self.load_policy(obs,result_trimmed,self.scale,p,S,progress,band*active_entry*watch_local,risk)
            result_trimmed=self.response(obs,result_trimmed,self.scale,p,progress,band*active_entry,risk,watch_next)
            # Reduce high hip effort on uneven ground without changing
            # either the previous-state encoding or the wheel projection.
            abduction=result_trimmed[:,:12:3]
            position=.125*abduction-obs[:,9:21:3]
            delta=.125*(abduction-obs[:,41:53:3])
            gap=position-.5*obs[:,25:37:3]
            over=(gap.abs()-p['guide_threshold']/80.).clamp_min(0.)
            guide_reduce=p['guide_unload']*guide_assist*(1.-p['guide_release']*guide_change)
            guide_multiplier=guide_reduce*(.5*(1.+S)+.5*(1.-S)*p['guide_side'])
            guide_multiplier=guide_multiplier*(.5*(1.+F)+.5*(1.-F)*p['guide_rear'])
            relief=-gap.sign()*torch.minimum(over*guide_multiplier,p['guide_cap'])
            up=torch.minimum((p['ratecap']-delta).clamp_min(0.),(.073-position).clamp_min(0.))
            dn=torch.minimum((p['ratecap']+delta).clamp_min(0.),(.073+position).clamp_min(0.))
            tick=.125*32./LEG_GRID
            guide_steps=torch.minimum((up/tick).floor(),torch.maximum(-(dn/tick).floor(),(relief/tick).round()))
            guide_new=abduction+guide_steps*(32./LEG_GRID)
            guide_old=result_trimmed[:,:12].reshape(-1,4,3)
            changed=torch.cat([guide_new.unsqueeze(-1),guide_old[:,:,1:]],2).flatten(1)
            adjust=torch.cat([changed,result_trimmed[:,12:]],1)
            result_trimmed=torch.where(guide_reduce>0.,adjust,result_trimmed)
            # Limit abduction effort without changing wheel targets.
            # Preserve joint angle and velocity bounds and history bits.
            units=self.scale[:,:12]
            leg=result_trimmed[:,:12]
            excess=units*leg-obs[:,9:21]-.5*obs[:,25:37]
            lateral=excess[:,::3]
            risk_left=(lateral.abs()-p['carryover_threshold']/80.).clamp_min(0.)
            residual=-lateral.sign()*risk_left
            pairs=(.5*(1.+S)+.5*(1.-S)*p['carryover_opposite'])
            pairs=pairs*(.5*(1.+F)+.5*(1.-F)*p['carryover_hind'])
            weight=reinforced*pairs
            gain=p['carryover_moment']*weight
            contact=(lateral.abs()*18.).clamp_max(1.)*weight
            release=excess[:,2::3]*p['carryover_knee']
            relief=torch.stack([gain*residual,-contact*(excess[:,1::3]*p['carryover_front']-.5*release),
                    -contact*release],dim=2).flatten(1)
            lim=p['carryover_limit']
            amount=torch.maximum(-lim,torch.minimum(lim,relief))
            error=units*leg-obs[:,9:21]
            current=(leg-obs[:,41:53])*units
            plus=torch.minimum((p['ratecap']-current).clamp_min(0.),(.073-error).clamp_min(0.))
            minus=torch.minimum((p['ratecap']+current).clamp_min(0.),(.073+error).clamp_min(0.))
            unit=units*(32./LEG_GRID)
            shift=torch.minimum((plus/unit).floor(),torch.maximum(-(minus/unit).floor(),(amount/unit).round()))
            altered=torch.cat([leg+shift*(32./LEG_GRID),result_trimmed[:,12:16]],dim=1)
            result_trimmed=torch.where(reinforced>0.,altered,result_trimmed)
            # Match the wheel travel to the leg before the full gait.
            # Preserve the wheel phase and the encoded leg history, with
            # the same position/slew constraints as load sharing.
            base=progress*(PRESS_KNOTS-1)
            place=torch.arange(PRESS_KNOTS,dtype=torch.float32,device=progress.device)
            dist=(base-place).abs()
            family=((2.-dist).clamp_min(0.).pow(3)-4.*(1.-dist).clamp_min(0.).pow(3))/6.
            table=parameters[:,PRESS_START:PRESS_STOP].reshape(-1,len(PRESS_LIMIT),PRESS_KNOTS)
            adjust=(table*family[:,None,:]).sum(2)
            envelope=smooth(progress/.063)*smooth((1.-progress)/.116)
            pressure=band*active_entry*envelope*p['press_gain']*(1.-p['press_risk']*risk)
            pressure=pressure*(1.-p['press_rough']*guide_shaking)
            press=pressure*adjust
            q_fr=result_trimmed[:,3:6]
            units=self.scale[:,3:6]
            since=units*(q_fr-obs[:,44:47])
            error=units*q_fr-obs[:,12:15]
            up=torch.minimum((p['ratecap']-since).clamp_min(0.),(.073-error).clamp_min(0.))
            dn=torch.minimum((p['ratecap']+since).clamp_min(0.),(.073+error).clamp_min(0.))
            tick=units*(32./LEG_GRID)
            residual=(press[:,:3].clamp(-.005,.005)/tick).round()
            shift=torch.minimum((up/tick).floor(),torch.maximum(-(dn/tick).floor(),residual))
            new_fr=q_fr+shift*(32./LEG_GRID)
            old_w=result_trimmed[:,12:16]
            c=p['x_center']
            delta=(5.*(old_w-obs[:,53:57])*S).mean(1,True)
            lower=(delta-.18).clamp_max(0.)*2./(1.+c)
            upper=(delta+.18).clamp_min(0.)*2./(1.+c)
            inc=torch.minimum(upper,torch.maximum(lower,press[:,3:4].clamp(-.073,.073)))
            pair=old_w+.1*((1.-S)-(1.+S)*c)*inc
            tuned=torch.cat([result_trimmed[:,:3],new_fr,result_trimmed[:,6:12],pair],dim=1)
            result_trimmed=torch.where((pressure>0.)&(c>=0.)&(c<=.55),tuned,result_trimmed)
            result_trimmed=self.rim_adjust(obs,result_trimmed,self.scale,p,S,progress,
                    band*active_entry,risk,next_x.clamp(-1.,1.),guide_shaking,guide_change)
            # Write the new digit in the nearest equivalent bin. The two
            # base-four digits below this position are unchanged.
            watch_word=(watch_next*511.).round()+2560.
            watch_bit=torch.floor(watch_word/self.watch_units)
            watch_bit=watch_bit-2.*torch.floor(watch_bit*.5)
            watch_legs=result_trimmed[:,:12]
            watch_index=torch.floor(watch_legs*(LEG_GRID/16.))
            watch_offset=watch_index-2.*torch.floor(watch_index*.5)
            watch_adjust=watch_bit-watch_offset
            # Use either neighboring bin for a nonmatching digit. Prefer
            # the one nearest the preceding physical target.
            watch_sign=torch.where(watch_legs>prev[:,:12],-1.,1.)
            watch_legs=watch_legs+watch_adjust.abs()*watch_sign*(16./LEG_GRID)
            watch_result=torch.cat([watch_legs,result_trimmed[:,12:]],1)
            # If a bit changes, choose the closer of the two equivalent
            # bins to the previous target. Preserve every lower digit.
            tag=3072.+(estimate*(511./7.)).round()
            next_bits=torch.floor(tag/self.watch_units)
            bits=next_bits-2.*torch.floor(next_bits*.5)
            proposed=watch_result[:,:12]
            number=torch.floor(proposed*(LEG_GRID/32.))
            current_bit=number-2.*torch.floor(number*.5)
            direction=torch.where(proposed>prev[:,:12],-1.,1.)
            coded=proposed+(bits-current_bit).abs()*direction*(32./LEG_GRID)
            watch_result=torch.cat([torch.where(estimating,coded,proposed),watch_result[:,12:16]],dim=1)
            # Reduce impact of the first load shift. Compute a smooth
            # trajectory in the entry phase and taper it when contact
            # departs from the nominal gait. Never change the wheel pair.
            place_phase=progress*steps*.5
            grid=torch.arange(TRANSFER_KNOTS,dtype=torch.float32,device=progress.device)
            dist=(place_phase-grid).abs()
            spline=((2.-dist).clamp_min(0.).pow(3)-4.*(1.-dist).clamp_min(0.).pow(3))/6.
            table=parameters[:,TRANSFER_BEGIN:TRANSFER_END].reshape(-1,12,TRANSFER_KNOTS)
            offset=(table*spline[:,None,:]).sum(2)
            edge=smooth((place_phase-.64)/1.65)*smooth((15.5-place_phase)/2.7)
            gain=band*active_entry*edge*p['place_gain']
            gain=gain*(1.-p['place_rough']*guide_shaking)*(1.-p['place_risk']*risk)
            gain=gain*(1.-p['place_noise']*smooth((watch_next-.29)/.42))
            units=self.scale[:,:12]
            pose=watch_result[:,:12]
            last=(pose-obs[:,41:53])*units
            error=units*pose-obs[:,9:21]
            plus=torch.minimum((p['ratecap']-last).clamp_min(0.),(.073-error).clamp_min(0.))
            minus=torch.minimum((p['ratecap']+last).clamp_min(0.),(.073+error).clamp_min(0.))
            # Whole increments preserve the phase, observer and heading
            # codes carried in the low bits of the previous action.
            quantum=units*(64./LEG_GRID)
            requested=(offset*gain).clamp(-.0072,.0072)
            step_ticks=torch.maximum(-(minus/quantum).floor(),
                    torch.minimum((plus/quantum).floor(),(requested/quantum).round()))
            placed=pose+step_ticks*(64./LEG_GRID)
            watch_result=torch.cat([torch.where(gain>0.,placed,pose),watch_result[:,12:]],dim=1)
            # Use the *current* proposal to infer the closed-loop change
            # expected from a small shift of the supporting legs. No
            # measurement of planar speed is available at deployment.
            score=(watch_word-2560.)/511.
            response=self.impulse_response(obs,watch_result,score,p)
            passed=smooth((progress-.67)/.25)
            edge=p['result_first']*(1.-passed)+p['result_floor']*passed
            level=passed+(1.-passed)*p['result_entry']
            wake=smooth((score-edge)/p['result_width'])
            enable=smooth((progress-p['result_lead'])/.074)
            gain=p['result_gain']*wake*level*enable*band*active_entry
            limits=self.impulse_response.limits
            q=watch_result[:,:12]
            last=(q-obs[:,41:53])*units
            err=units*q-obs[:,9:21]
            more=torch.minimum((p['ratecap']-last).clamp_min(0.),(.073-err).clamp_min(0.))
            less=torch.minimum((p['ratecap']+last).clamp_min(0.),(.073+err).clamp_min(0.))
            change=torch.maximum(-limits,torch.minimum(limits,response*gain))
            # Preserve all phase and observer information. Bound the
            # incremental response even when the feedback is saturated.
            move=torch.maximum(-(less/quantum).floor(),torch.minimum((more/quantum).floor(),change.round()))
            current=q+move*(64./LEG_GRID)
            watch_result=torch.cat([torch.where(gain>0.,current,q),watch_result[:,12:]],dim=1)
            # Estimate the action change that reduces wheel effort. Fade
            # this path as the contact recovery branch above becomes active.
            trim=self.support_effort(obs,watch_result,score,p)
            late=smooth((progress-.76)/.24)
            ramp=p['effort_ramp']*(1.-late)+late
            sampled=trim*p['effort_gain']*ramp
            position=progress*(EFFORT_KNOTS-1.)
            knots=torch.arange(EFFORT_KNOTS,dtype=torch.float32,device=progress.device)
            span=(position-knots[None,:]).abs()
            start_curve=((2.-span).clamp_min(0.).pow(3)-4.*(1.-span).clamp_min(0.).pow(3))/6.
            start=parameters[:,EFFORT_INITIAL:EFFORT_CYCLE].reshape(-1,len(EFFORT_FIELDS),EFFORT_KNOTS)
            cycle=parameters[:,EFFORT_CYCLE:EFFORT_END].reshape(-1,len(EFFORT_FIELDS),FINISH_KNOTS)
            lead=(start*start_curve[:,None,:]).sum(2)
            repeat=(cycle*curve[:,None,:]).sum(2)
            fit=((1.-late)*lead+late*repeat*p['effort_settled'])*p['effort_fit']
            fade=p['effort_fade']
            quiet=smooth((p['effort_threshold']+fade-score)/fade)
            quiet=quiet*(1.-p['effort_rough']*guide_shaking)*(1.-p['effort_guide']*risk)
            drive=quiet*band*active_entry
            required=(sampled+fit)*drive
            result=self.support_effort.apply_trim(obs,watch_result,units,S,p,required)
            armed=(p['effort_gain']>0.)|(p['effort_fit']>0.)
            allowed=armed&(drive>0.)&(p['x_center']>=0.)&(p['x_center']<=.55)
            watch_result=torch.where(allowed,result,watch_result)
            # A smooth opening trajectory and a separate correction for
            # stance width. The entry clock stops advancing at cruise.
            ref=p['spread_start']+p['spread_range']*smooth(progress)
            width=((narrowed-ref)/p['spread_band']).clamp(-1.,1.)
            quiet=smooth((p['spread_watch']+p['spread_soft']-score)/p['spread_soft'])
            quiet=quiet*(1.-p['spread_tilt']*guide_change)
            edge=smooth((p['spread_stop']-progress)/p['spread_fade'])*smooth(progress/.037)
            level=active_entry*band*edge*p['spread_gain']
            level=level*(quiet+p['spread_low']*(1.-quiet))
            entry=parameters[:,WIDTH_INITIAL:WIDTH_MIDDLE].reshape(-1,len(WIDTH_FIELDS),EFFORT_KNOTS)
            stance=parameters[:,WIDTH_MIDDLE:WIDTH_END].reshape(-1,len(WIDTH_FIELDS),EFFORT_KNOTS)
            mid=(entry*start_curve[:,None,:]).sum(2)
            change=(stance*start_curve[:,None,:]).sum(2)
            mix=(mid+width*change)*level
            # After stance entry, use the measured gait phase. Back off
            # on strong resistance, tilt or a disturbance. The common
            # action envelope below applies to the combined increments.
            steady=smooth((progress-p['poststep_begin'])/p['poststep_fade'])
            calm=smooth((p['poststep_quiet']+p['poststep_rolloff']-score)/p['poststep_rolloff'])
            calm=calm+p['poststep_rough']*(1.-calm)
            phase_gain=active_entry*band*steady*p['poststep_gain']*calm
            phase_gain=phase_gain*(1.-guide_change*p['poststep_tilt'])*(1.-press_now*p['poststep_loaded'])
            harmonic=parameters[:,POSTSTEP_INITIAL:POSTSTEP_END].reshape(-1,len(WIDTH_FIELDS),FINISH_KNOTS)
            phase_action=(harmonic*curve[:,None,:]).sum(2)
            mix=mix+phase_action*phase_gain
            slide,twist,open_legs,cross,bend,roll,pair,lean,lead,shear,sway=mix.split(1,1)
            # Coefficients are in coarse action ticks. Knee and hip
            # increments are coupled to limit wheel pitch changes.
            hip=20.*slide+15.*F*twist+16.*S*open_legs+15.*D*cross
            knee=F*(8.*bend+9.*S*roll+8.*D*pair+7.*F*lean)
            thigh=F*(6.*lead+5.*F*shear+6.*S*sway)-.5*knee
            delta=torch.stack((hip.clamp(-32.,32.),thigh.clamp(-13.,13.),
                               knee.clamp(-18.,18.)),dim=2).reshape(-1,12)
            q=watch_result[:,:12]
            last=(q-obs[:,41:53])*units
            err=q*units-obs[:,9:21]
            quantum=units*(64./LEG_GRID)
            up=torch.minimum((p['ratecap']-last).clamp_min(0.),(.073-err).clamp_min(0.))
            down=torch.minimum((p['ratecap']+last).clamp_min(0.),(.073+err).clamp_min(0.))
            ticks=torch.maximum(-(down/quantum).floor(),torch.minimum((up/quantum).floor(),delta.round()))
            step=q+ticks*(64./LEG_GRID)
            watch_result=torch.cat((torch.where((level>0.)|(phase_gain>0.),step,q),watch_result[:,12:]),1)
            # The learned correction acts only above a sensor threshold.
            # Suppress it when the command leaves the pure lateral band.
            urgent=smooth((score-p['contact860_level'])/p['contact860_fade'])
            gap=smooth((progress-p['contact860_delay']+.05)/.05)
            contact_gain=active_entry*band*urgent*gap*p['contact860_gain']
            contact_gain=contact_gain*(1.-p['contact860_risk']*risk)
            contact_gain=contact_gain*(1.-p['contact860_heading']*turn_margin)
            contact_gain=contact_gain*(1.-p['contact860_shake']*guide_shaking)
            contact_gain=contact_gain*(1.-late+p['contact860_steady']*late)
            watch_result=self.contact_correction(obs,watch_result,score,p,contact_gain,units)
            # Act on the bounded proposal rather than on the first
            # network's unconstrained outputs. Each correction stays
            # inside the same position and per-cycle rate envelope.
            urgent=smooth((score-p['contact948_level'])/p['contact948_fade'])
            gap=smooth((progress-p['contact948_delay']+.05)/.05)
            gain948=active_entry*band*urgent*gap*p['contact948_gain']
            gain948=gain948*(1.-p['contact948_risk']*risk)
            gain948=gain948*(1.-p['contact948_heading']*turn_margin)
            gain948=gain948*(1.-p['contact948_shake']*guide_shaking)
            gain948=gain948*(1.-late+p['contact948_steady']*late)
            watch_result=self.contact_stage2(obs,watch_result,score,p,gain948,units)
            # Opposing fore/aft and diagonal speeds continue to encode
            # the gait. Only the common and steering components change.
            # Fade out before steady travel, on slopes and under shocks.
            flat=smooth((p['rim_entry_watch']+p['rim_entry_rolloff']-score)/p['rim_entry_rolloff'])
            confidence=p['rim_entry_minimum']+(1.-p['rim_entry_minimum'])*flat
            ramp=smooth(progress/p['rim_entry_begin'])*smooth((1.-progress)/p['rim_entry_fade'])
            release=(1.-risk*p['rim_entry_risk'])*(1.-guide_shaking*p['rim_entry_shake'])
            level=active_entry*band*ramp*confidence*release*(1.-guide_change*p['rim_entry_guide'])
            profile=parameters[:,RIM_ENTRY_INITIAL:RIM_ENTRY_END].reshape(-1,2,EFFORT_KNOTS)
            offset=(profile*start_curve[:,None,:]).sum(2)
            spread=(narrowed+.017-.16*smooth(progress))/.024
            roll=offset[:,0:1]+p['rim_entry_width']*spread.clamp(-1.,1.)
            steer=offset[:,1:2]*p['rim_entry_steer']
            load=obs[:,38:39]*20.-watch_result[:,13:14]*5.
            load=torch.minimum(p['rim_entry_load_cap'],torch.maximum(-p['rim_entry_load_cap'],load))
            bias=p['rim_entry_unload']*load*(1.-p['rim_entry_couple']*.5*(S+1.))
            trim=(roll+steer*S+bias)*p['rim_entry_gain']
            # Scale all four as a group. Individual clipping could
            # disturb recovery of the phase from the next observation.
            span=trim.abs().amax(1,True)
            safe_scale=p['rim_entry_cap']/torch.maximum(p['rim_entry_cap'],span)
            shift=trim*(level*safe_scale*.2)
            adjusted=watch_result[:,12:16]+shift
            use_rim=(level>0.)&(p['rim_entry_gain']>0.)
            result_rim=torch.where(use_rim,adjusted,watch_result[:,12:16])
            watch_result=torch.cat((watch_result[:,:12],result_rim),1)
            # On a cross slope a narrowing stance can leave too little
            # support during the first stride. Keep a wider stance when
            # both the tilt forecast and the contact monitor warrant it.
            # No terrain flag or base position is needed. Use a wider tilt
            # envelope here so the response does not vanish at 4 degrees.
            bank_r=obs[:,4:5]-p['balance_guard_rate']*(obs[:,0:1]*4.).clamp(-.37,.37)
            bank=smooth((bank_r-p['balance_guard_start'])/p['balance_guard_span'])
            bank=bank*smooth((score-p['balance_guard_minimum'])/p['balance_guard_fade'])
            bank=bank*active_entry*p['balance_guard_enable']*smooth((.29-r.abs()-pitch.abs())/.10)
            hip=p['balance_guard_hip']-p['balance_guard_wide']*S
            twist=p['balance_guard_turn']*(-9.*obs[:,2:3]).clamp(-1.,1.)
            hip=hip+F*(p['balance_guard_fore']+twist)
            bend=(p['balance_guard_low']-S*p['balance_guard_knee'])*F
            adjust=torch.stack((hip,-.5*bend,bend),dim=2).flatten(1)
            increments=(adjust*bank).round()
            q=watch_result[:,:12]
            last=(q-obs[:,41:53])*units
            err=q*units-obs[:,9:21]
            quantum=units*(64./LEG_GRID)
            up=torch.minimum((p['ratecap']-last).clamp_min(0.),(.073-err).clamp_min(0.))
            dn=torch.minimum((p['ratecap']+last).clamp_min(0.),(.073+err).clamp_min(0.))
            ticks=torch.maximum(-(dn/quantum).floor(),torch.minimum((up/quantum).floor(),increments))
            legs=torch.where(bank>0.,q+ticks*(64./LEG_GRID),q)
            watch_result=torch.cat((legs,watch_result[:,12:16]),1)
            catch_permission=active_entry*band
            watch_result=self.contact_guard(obs,watch_result,score,p,catch_permission,units,
                    self.contact_correction.leg_basis,self.contact_correction.bounds)
            watch_result=self.secondary_guard(obs,watch_result,score,p,catch_permission,units,
                    self.contact_correction.leg_basis,self.contact_correction.bounds,progress)
            selected=torch.where(watch_enable,watch_result,result_trimmed)
            # Offset excess effort in the right rear abduction joint.
            # Only relative joint angles, gyro, gravity, command and the
            # previous SDK action are available at this control boundary.
            rear=lambda name:p['rear_clip_'+name]
            hip_u=selected[:,:12:3]*.125
            hip_q=obs[:,9:21:3]
            hip_v=20.*obs[:,25:37:3]
            hip_prev=.125*obs[:,41:53:3]
            motion=hip_u-hip_prev
            # During the held command the position continues moving. Mix
            # measured velocity and desired increment to estimate demand.
            demand=80.*(hip_u-hip_q-rear('age')*motion)-2.*rear('damp')*hip_v
            hr_drive=demand[:,3:4]
            knee_load=(80.*(selected[:,2:12:3]*units[:,2:12:3]-obs[:,11:21:3])
                       -40.*obs[:,27:37:3])
            touching=smooth((-F*knee_load-.35)/2.95)
            share_rear=touching[:,3:4]
            lever=(hip_q[:,3:4]+hip_q[:,2:3])
            envelope=rear('margin')*(1.+rear('shift')*hr_drive.sign())
            envelope=envelope*(1.+rear('support')*(share_rear-.5))
            denied=hr_drive.sign()*(hr_drive.abs()-envelope).clamp_min(0.)
            drift=rear('feedback')*80.*lever.clamp(-.024,.024)
            excess=denied+drift
            extent=rear('extent')
            relief=torch.maximum(-extent,torch.minimum(extent,excess))
            # Include the motion of the supporting diagonal in the mixing
            # fraction. A positive cross gain leaves the rear torque sum
            # unchanged when it reaches one.
            loading=rear('air')+(1.-rear('air'))*share_rear
            legs_pair=touching[:,0:1]+share_rear-touching[:,1:2]-touching[:,2:3]
            loading=loading*(1.+rear('lean')*.5*legs_pair)
            speed_y=smooth((obs[:,7:8]-.018)/.018)*smooth((.078-obs[:,7:8])/.018)
            speed_y=speed_y*smooth((.002-obs[:,8:9].abs())/.0015)
            speed_yaw=smooth((obs[:,8:9]-.021)/.018)*smooth((.078-obs[:,8:9])/.018)
            speed_yaw=speed_yaw*smooth((.002-obs[:,7:8].abs())/.0015)
            available=(speed_y+speed_yaw)*smooth((.002-obs[:,6:7].abs())/.0015)*marked.float()
            available=available*smooth((rear('tilt')-r.abs()-.66*pitch.abs())/.025)
            available=available*(rear('first')+(1.-rear('first'))*smooth((progress-.24)/.71))
            # All corrections are bounded before quantization. Reduce
            # authority when the hip is moving along the predicted torque.
            rise=(hip_v[:,3:4]*hr_drive.sign()).clamp(-1.6,1.6)
            mix=(loading*(1.-rear('rise')*rise)).clamp(0.,1.)
            cut=rear('gain')*available*mix*relief
            cfront=rear('front')*.5
            cd=rear('diagonal')*.5
            cross=rear('cross')+rear('extra')*(touching[:,2:3]-.5)
            recoil=(fl*(cfront+cd)+fr*(cfront-cd)+hl*cross-hr)
            hip_step=(recoil+rear('roll')*S+rear('drag')*F)*cut
            flex_step=F*(hr-hl)*rear('knee')*cut
            hinge_step=rear('axle')*(hr-hl)*cut-.5*flex_step
            correction=torch.stack((hip_step,hinge_step,flex_step),2).flatten(1)/80.
            min_unit=units*(64./LEG_GRID)
            steps_needed=(correction.clamp(-.038,.038)/min_unit).round()
            original=selected[:,:12]
            last=(original-obs[:,41:53])*units
            error=original*units-obs[:,9:21]
            upper=torch.minimum((p['ratecap']-last).clamp_min(0.),(.073-error).clamp_min(0.))
            lower=torch.minimum((p['ratecap']+last).clamp_min(0.),(.073+error).clamp_min(0.))
            ticks=torch.maximum(-(lower/min_unit).floor(),torch.minimum((upper/min_unit).floor(),steps_needed))
            adjusted=original+ticks*(64./LEG_GRID)
            selected=torch.cat((torch.where(ticks.abs()>.5,adjusted,original),selected[:,12:16]),1)
            # When returning to low-speed forward rolling, a compact
            # stance can produce a persistent common outward hip torque.
            # Reduce this component while retaining differential balance.
            # No wheel, knee or thigh targets are changed here.
            area=obs[:,6:7]
            narrow=((obs[:,9:21:3]*self.side).mean(1,True)-p['relief_lower'])/p['relief_span']
            active_width=smooth(narrow)*smooth((area-.022)/.022)*smooth((.11-area)/.035)
            active_width=active_width*smooth((.003-obs[:,7:9].abs().sum(1,True))/.002)
            active_width=active_width*marked.float()*smooth((-obs[:,5:6]-.95)/.035)
            target=selected[:,:12:3]
            actual=obs[:,9:21:3]-target*.125
            outward=(actual+p['relief_rate']*obs[:,25:37:3])*self.side-p['relief_limit']
            single=outward.clamp_min(0.)
            equal=outward.mean(1,True).clamp_min(0.)
            proposal=single+p['relief_shared']*(equal-single)
            change=p['relief_gain']*active_width*proposal
            before=(obs[:,41:53:3]-target)*.125*self.side
            change=change+active_width*p['relief_fade']*(before-change)
            cap=(p['relief_opening']+before).clamp_min(0.)
            offset=torch.minimum(change.clamp(0.,.078),cap)*self.side
            adjusted=target+(offset*8192.).round()*(64./LEG_GRID)
            leg=torch.stack((adjusted,selected[:,1:12:3],selected[:,2:12:3]),dim=2).reshape(-1,12)
            trim=torch.cat((leg,selected[:,12:]),1)
            legs_only=torch.where((active_width>0.)&(p['relief_gain']>0.),trim,selected)
            # A compact stance needs less differential effort from the
            # right wheels than the factory-width rollout. Preserve the
            # difference between front and rear targets on each side.
            # Approach the requested rolling velocity with a bounded
            # correction that vanishes once the target has been reached.
            compactness=(obs[:,9:21:3]*self.side).mean(1,True)
            response=smooth((compactness-.045)/.045)*smooth((area-.031)/.015)
            response=response*smooth((.076-area)/.017)*smooth((-obs[:,5:6]-.95)/.035)
            response=response*smooth((.003-obs[:,7:9].abs().sum(1,True))/.002)*marked.float()
            rates=legs_only[:,12:]*5.
            steering=-p['rim_relief_beta']*(rates*self.side).mean(1,True)
            cap=p['rim_relief_cap']
            correction=torch.minimum(cap,torch.maximum(-cap,steering))
            pace=-rates.mean(1,True)
            desired=(area*20.)*p['rim_relief_target']
            reach=(pace-desired).clamp(-.047,0.)*smooth((pace-.11)/.28)
            forward_push=p['rim_relief_approach']*reach
            roll=legs_only[:,12:]+(.2*response)*(self.side*correction+forward_push)
            active_roll=(response>0.)&((p['rim_relief_beta']>0.)|(p['rim_relief_approach']>0.))
            # Preserve the existing low two digits on each leg. Store
            # the filtered measurement in the next two only. This uses
            # the same binary grid as the existing two-state packet.
            current=legs_only[:,:12]
            y=current*LEG_GRID
            lowbits=(y-4.*torch.floor(y*.25))/LEG_GRID
            digits=self.retain_turn((current-lowbits)*.25,turncycle_estimate/.155,self.cyclic_digits)
            packet=4.*digits+lowbits
            update=torch.cat((packet,legs_only[:,12:]),1)
            legs_only=torch.where(use_cyclic,update,legs_only)
            # During entry the lower digits carry the yaw integral.
            # Store a pair of 8-bit IMU estimates above those digits.
            # The settled-phase observer cannot read this signature.
            sh_current=legs_only[:,:12]
            sh_all=sh_current*LEG_GRID
            sh_low=(sh_all-4.*torch.floor(sh_all*.25))/LEG_GRID
            sh_high=self.retain_turn((sh_current-sh_low)*.25,sh_value,self.shock_digits)
            sh_saved=4.*sh_high+sh_low
            sh_out=torch.cat((sh_saved,legs_only[:,12:]),1)
            legs_only=torch.where(sh_live,sh_out,legs_only)
            return torch.where(active_roll,torch.cat((legs_only[:,:12],roll),1),legs_only)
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
