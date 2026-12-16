"""Compare two frozen S10 policies offline on the three isolated physical commands.

Only the Python MuJoCo scene and ONNX Runtime are used. No network
transport, SDK build, GPU or simulator training environment is required.
The separate zero-command pass is a drift diagnostic. A positive result
requires positive progress in both the instantaneous and initial frames.
Temperatures are never inferred from the recorded torques.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

import baseline as b
from s10 import motion


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(test, detail):
    if not test:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data, verify):
    if verify:
        check(path.read_bytes() == data, f'Output differs in {path.name}')
    else:
        with path.open('xb') as f:
            f.write(data)


def csvfile(path, rows, verify):
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    save(path, s.getvalue().encode(), verify)


def describe(out, actor, label, axis, command, arrays, seconds, verify, session):
    ticks = seconds * b.HZ
    shapes = {'states': (ticks + 1, 5), 'joint_torque': (ticks * b.DECIMATION, 16),
              'joint_speed': (ticks + 1, 16), 'obs': (ticks, 57),
              'actions': (ticks, 16), 'body_increments': (ticks, 3)}
    check(set(shapes) == set(arrays), 'Unexpected trace layout')
    for key, size in shapes.items():
        arr = arrays[key]
        check(arr.shape == size and np.isfinite(arr).all(), f'Invalid {key}')
    obs = arrays['obs']
    actions = arrays['actions']
    np.testing.assert_array_equal(obs[:, 6:9], np.broadcast_to(command, (ticks, 3)))
    np.testing.assert_array_equal(obs[1:, 41:57], actions[:-1])
    if verify:
        for sample, expected in zip(obs, actions):
            result = session.run(['actions'], {'obs': sample[None]})[0][0]
            np.testing.assert_array_equal(result, expected)
    p = arrays['states']
    poses = p[:, [0, 1, 3]]
    t = np.arange(len(p)) / b.HZ
    commands = np.broadcast_to(command, (len(t), 3))
    pose_csv = io.StringIO()
    wr = csv.writer(pose_csv, lineterminator='\n')
    wr.writerow(['time_s', 'x_m', 'y_m', 'yaw_rad', *motion.AXES])
    for stamp, point in zip(t, poses):
        wr.writerow([stamp, *point, *command])
    save(out / (actor + '-' + label + '.csv'), pose_csv.getvalue().encode(), verify)
    if axis is None:
        info = motion.idle_report(t, poses, commands)
    else:
        info = motion.report(t, poses, commands, axis)
        z = motion.path(poses)[0][:, axis]
        span = b.HZ // 5
        info['min_200ms_speed'] = float((z[span:] - z[:-span]).min() * b.HZ / span)
    body, world = b.displacement(p)
    np.testing.assert_allclose(body, arrays['body_increments'], atol=1.e-12, rtol=1.e-10)
    np.testing.assert_allclose(info['body_mean'], body.sum(0) / seconds, atol=1.e-10, rtol=1.e-10)
    np.testing.assert_allclose(info['net_in_start_frame'], world, atol=1.e-10, rtol=1.e-10)
    torque = arrays['joint_torque']
    speed = arrays['joint_speed'][:, b.TO_POLICY[:12]]
    info.update(physical_command=command.tolist(), raw_input=(command / b.DDS_GAIN).tolist(),
                min_height_m=float(p[:, 2].min()), peak_tilt_deg=float(np.degrees(p[:, 4].max())),
                upright=bool(p[:, 2].min() > .235 and p[:, 4].max() < np.pi/4.),
                joint_rms_Nm=np.sqrt((torque**2).mean(0)).tolist(),
                joint_peak_Nm=np.abs(torque).max(0).tolist(),
                rms_Nm=float(np.sqrt((torque**2).mean())),
                leg_speed_delta_rms_rad_s=float(np.sqrt(np.mean(np.diff(speed, axis=0)**2))))
    return info


def run(args):
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled')
    selected = None
    if args.tag is None:
        selected = read(Path('selection.json'))
        args.tag = selected['tag']
    check(re.fullmatch(r's[0-9]+[a-z]+', args.tag), 'Use a recorded policy tag')
    check(sha(b.POLICY) == b.POLICY_SHA256, 'Unexpected factory policy')
    candidate = Path('models') / (args.tag + '.onnx')
    digest = sha(candidate)
    params = read(candidate.with_suffix('.json'))
    check(digest == params['policy_sha256'], 'Model hash mismatch')
    check(b.POLICY_SHA256 == params['original_sha256'], 'Different SDK source')
    if selected is not None:
        check(selected['sha256'] == digest, 'Selection hash mismatch')
    out = args.out
    if args.verify:
        old = read(out / 'summary.json')
        check(old['candidate_sha256'] == digest, 'Trace belongs to a different model')
        if args.seconds is None:
            args.seconds = old['seconds']
    else:
        if args.seconds is None:
            args.seconds = 10
        check(args.seconds >= 3, 'Use at least 3 seconds per independent command')
        out.mkdir(exist_ok=False, parents=True)
    check(args.seconds >= 3, 'Short run')
    check(b.HZ == 50 and b.DECIMATION == 20, 'Unexpected control period')
    model = b.load_model('flat')
    actors = {'official': b.POLICY, 'candidate': candidate}
    results = {who: {} for who in actors}
    hashes = {}
    reference = {}
    for who, path in actors.items():
        session = b.policy_session(path)
        for label, command in b.cases(False):
            axis = None if label == 'idle' else ['physical_x', 'physical_y', 'physical_yaw'].index(label)
            file = out / (who + '-' + label + '.npz')
            if args.verify:
                check(sha(file) == old['traces'][file.name], 'Trajectory hash mismatch')
                with np.load(file, allow_pickle=False) as data:
                    values = dict(data)
            else:
                _, values = b.trial(model, session, 'flat', command, seconds=args.seconds, settle=5)
                with file.open('xb') as handle:
                    np.savez_compressed(handle, **values)
            hashes[file.name] = sha(file)
            # At the first motion frame only the three command channels
            # may differ. All other sensor channels and history are matched.
            for field in ('states', 'obs', 'joint_speed'):
                start = values[field][0].copy()
                if field == 'obs':
                    start[6:9] = 0.
                np.testing.assert_array_equal(start, reference.setdefault(field, start))
            result = describe(out, who, label, axis, command, values, args.seconds, args.verify, session)
            if axis is not None:
                result['relative_to_idle'] = motion.relative_to_idle(result, results[who]['idle'])
            results[who][label] = result
    comparison = []
    motors = []
    for a, label in enumerate(('physical_x', 'physical_y', 'physical_yaw')):
        axis = motion.AXES[a]
        base, target = results['official'][label], results['candidate'][label]
        for j, joint in enumerate(b.NAMES):
            first, second = base['joint_rms_Nm'][j], target['joint_rms_Nm'][j]
            motors.append(dict(axis=axis, joint=joint, official_rms_Nm=first,
                               candidate_rms_Nm=second, delta_rms_Nm=second-first,
                               delta_mean_square_Nm2=second*second-first*first,
                               official_peak_Nm=base['joint_peak_Nm'][j],
                               candidate_peak_Nm=target['joint_peak_Nm'][j]))
        worst = max(motors[-16:], key=lambda z: z['delta_rms_Nm'])
        change = worst['delta_rms_Nm']
        row = dict(axis=axis, unit='rad/s' if a == 2 else 'm/s', request=.05,
                   raw_input=target['raw_input'][a], official_mean=base['body_mean'][a],
                   candidate_mean=target['body_mean'][a],
                   candidate_minus_idle=target['relative_to_idle']['body_mean'][a],
                   net_progress=target['net_in_start_frame'][a],
                   positive_direction=target['signed_motion_positive'], upright=target['upright'],
                   candidate_first_s=target['early_mean'][a], min_1s=target['min_rolling_second'],
                   min_200ms=target['min_200ms_speed'], max_deviation_m=target['max_deviation_m'],
                   official_rms_Nm=base['rms_Nm'], candidate_rms_Nm=target['rms_Nm'],
                   largest_delta_joint=worst['joint'], largest_delta_Nm=change)
        comparison.append(row)
        print(f"{axis:<12} official {row['official_mean']:+.6f}  {args.tag} {row['candidate_mean']:+.6f} "
              f"{row['unit']}  min 1 s {row['min_1s']:+.6f}  max paired change {change:+.5f} Nm")
    csvfile(out / 'comparison.csv', comparison, args.verify)
    csvfile(out / 'motors.csv', motors, args.verify)
    document = dict(tag=args.tag, candidate_sha256=digest, official_sha256=b.POLICY_SHA256,
                    seconds=args.seconds, warmup_s=5, joint_order=b.NAMES, traces=hashes,
                    software=dict(numpy=np.__version__, mujoco=b.mj.__version__, ort=b.runtime_version()),
                    results=results)
    save(out / 'summary.json', (json.dumps(document, sort_keys=True, indent=1, allow_nan=False)+'\n').encode(), args.verify)
    print('Verified' if args.verify else 'Saved', out)
    print('Flat MuJoCo trajectories only. Joint torques do not measure motor temperatures.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('quick-result'))
    parser.add_argument('--tag', help='Override selection.json with a bundled model tag')
    parser.add_argument('--seconds', type=int, help='Seconds per motion and idle trial, default 10')
    parser.add_argument('--verify', action='store_true', help='Check the records and repeat inference at every observation')
    run(parser.parse_args())
