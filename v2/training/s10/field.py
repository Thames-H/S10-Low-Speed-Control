"""Compare recorded S10 gait and obstacle trials offline. No transport."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from .temperature import NAMES
from .motion import AXES

LEGS = tuple(name for name in NAMES if '_wheel_' not in name)
GAIT = ('time_s', *AXES, 'gravity_z', 'gyro_x_rad_s', 'gyro_y_rad_s', *LEGS)
TRIALS = ('condition', 'pair', 'official_pass', 'candidate_pass')
PERIOD = .02


def rows(path, required):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        records = csv.DictReader(f)
        columns = records.fieldnames or []
        if len(columns) != len(set(columns)) or set(required) - set(columns):
            raise ValueError(f'Missing or duplicate columns in {path}')
        for row in records:
            if None in row or any(not (row[k] or '').strip() for k in required):
                raise ValueError(f'Incomplete row or unlabelled column at {path} line {records.line_num}')
            yield tuple(row[k].strip() for k in required)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def motion_samples(path):
    data = np.asarray(list(rows(path, GAIT)), dtype=np.float64)
    if len(data) < 3 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError('Expected finite samples with increasing timestamps')
    if np.max(np.abs(data[:, 4])) > 1.00001:
        raise ValueError('Use the vertical component of the unit gravity vector')
    t = data[:, 0] - data[0, 0]
    if t[-1] < 2*PERIOD - 1.e-9:
        raise ValueError('Need at least two control periods')
    return t, data[:, 1:]


def gait(official, candidate):
    sources = [motion_samples(p) for p in (official, candidate)]
    duration = min(t[-1] for t, _ in sources)
    if abs(sources[0][0][-1] - sources[1][0][-1]) > 1.e-6:
        raise ValueError('Use the same command interval including the initial pose')
    # Compare the same number of 20 ms intervals. Do not fill beyond a log.
    count = int(np.floor(duration/PERIOD + 1.e-9))
    grid = np.arange(count+1, dtype=np.float64)*PERIOD
    metrics, checks, commands = {}, {}, []
    for label, (t, values), src in zip(('official', 'candidate'), sources, (official, candidate)):
        # A command is held until the next update. Sensor channels alone
        # use piecewise linear interpolation.
        commands.append(values[np.searchsorted(t, grid + 1.e-9, side='right') - 1, :3])
        data = np.stack([np.interp(grid, t, col) for col in values[:, 3:].T], axis=1)
        speed = data[:, 3:]
        differences = np.diff(speed, axis=0)
        tilt = np.arccos(np.clip(-data[1:, 0], -1., 1.))
        metrics[label] = dict(
            leg_speed_rms_rad_s=float(np.sqrt((speed[1:]**2).mean())),
            leg_delta_rms_rad_s=float(np.sqrt((differences**2).mean())),
            gyro_xy_rms_rad_s=float(np.sqrt((data[1:, 1:3]**2).sum(1).mean())),
            tilt_rms_deg=float(np.rad2deg(np.sqrt((tilt**2).mean()))),
            tilt_max_deg=float(np.rad2deg(tilt.max())))
        checks[label] = dict(samples=len(t), largest_gap_s=float(np.diff(t).max()),
                             gaps_over_period=int((np.diff(t)>PERIOD+1.e-8).sum()),
                             sha256=digest(src))
    if not np.allclose(*commands, rtol=0., atol=1.e-6):
        raise ValueError('Recorded physical commands differ at the comparison instants')
    change = {k:metrics['candidate'][k]-x for k,x in metrics['official'].items()}
    return dict(**metrics, delta=change, sources=checks, period_s=PERIOD,
                intervals=count, compared_s=float(grid[-1]),
                remaining_s=float(max(0., duration-grid[-1])),
                command_grid_sha256=hashlib.sha256(commands[0].astype('<f8').tobytes()).hexdigest(),
                same_file=checks['official']['sha256']==checks['candidate']['sha256'])


def obstacles(file):
    # A condition identifies a fixed geometry, surface, speed, start and
    # payload. The user supplies the pass decision under the site protocol.
    seen = set()
    pairs = []
    grouped = {}
    for condition, trial, old, new in rows(file, TRIALS):
        key = condition, trial
        if key in seen:
            raise ValueError(f'Duplicate trial {key}')
        seen.add(key)
        if old not in ('0','1') or new not in ('0','1'):
            raise ValueError(f'Pass fields must be 0 or 1 in {key}')
        row = dict(condition=condition, pair=trial, official=int(old), candidate=int(new))
        pairs.append(row)
        grouped.setdefault(condition, []).append(row)
    if not pairs:
        raise ValueError('No obstacle trials found')

    def summary(records):
        om = sum(r['official'] for r in records)
        cm = sum(r['candidate'] for r in records)
        return dict(total=len(records), official_pass=om, candidate_pass=cm,
                    rate_delta=(cm-om)/len(records),
                    both_failed=sum(r['official']==r['candidate']==0 for r in records),
                    lost=[r for r in records if r['official']>r['candidate']],
                    gained=[r for r in records if r['official']<r['candidate']])

    return dict(sha256=digest(file), overall=summary(pairs),
                conditions={k:summary(v) for k,v in grouped.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='task', required=True)
    motion = sub.add_parser('gait')
    motion.add_argument('--official', required=True, type=Path)
    motion.add_argument('--candidate', required=True, type=Path)
    course = sub.add_parser('obstacles')
    course.add_argument('--trials', required=True, type=Path)
    for p in (motion,course):
        p.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.task=='gait':
        result = gait(args.official,args.candidate)
        for name,c in result['sources'].items():
            if c['gaps_over_period']:
                print('Check sampling gaps',name,c['largest_gap_s'])
        if result['same_file']:
            print('WARNING both input files have identical contents')
        print('candidate minus official',result['delta'])
    else:
        result = obstacles(args.trials)
        r = result['overall']
        print('trials',r['total'],'official',r['official_pass'],'candidate',r['candidate_pass'],
              'lost',len(r['lost']),'gained',len(r['gained']))
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
