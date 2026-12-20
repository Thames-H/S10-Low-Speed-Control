"""Align matched obstacle trials to first simulated tire loading.

This is a second pass over existing approach data. Recompute the exact
action and state hashes before using wheel loads for analysis. The box
force sensor never feeds back into the policy. Neither aligned windows
nor trial subsets change any pass/fail decisions.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

import baseline as b
from .approach import AXES, ROLES, schedule, summarize
from .batch import Domain, prepare
from .protocol import Initial, commands, rollout
from .terrain import obstacle

# Fixed control-tick windows, relative to the tick containing the first
# 1 N tire load on any non-floor box. The whole 20 ms tick belongs to hit.
WINDOWS = dict(incoming=(-15, 0), hit=(0, 12), climb=(12, 65), recovery=(65, 110))
THRESHOLD = 1.
METRICS = ('vx', 'tilt_deg', 'gyro_rms', 'leg_delta_rms', 'target_delta_rms',
           'torque_rms', 'torque_peak', 'abs_power_W', 'box_peak_N', 'box_impulse_Ns')


def windows(h, boxes, switch_tick):
    """Describe a single post-switch contact, including incomplete approaches."""
    if (h.ndim != 2 or h.shape[1] != 48 or boxes.shape != (len(h), 20, 4)
            or not 0 <= switch_tick < len(h) or not np.isfinite(h).all()
            or not np.isfinite(boxes).all() or np.any(boxes < 0)):
        raise ValueError('Invalid obstacle contact history')
    loads = boxes.reshape(-1, 4)
    first = np.flatnonzero(loads.max(1) >= THRESHOLD)
    times = []
    for k in range(4):
        candidates = np.flatnonzero(loads[:, k] >= THRESHOLD)
        times.append(int(candidates[0] - switch_tick * 20) if len(candidates) else None)
    result = dict(ms=None, wheel_ms=times, wheel=None, phases={})
    if not len(first):
        return result
    t = int(first[0])
    result.update(ms=t - switch_tick * 20, wheel=int(np.argmax(loads[t])))
    tick = t // 20
    for key, (begin, end) in WINDOWS.items():
        if tick + begin < switch_tick or tick + end > len(h):
            continue
        a = slice(tick + begin, tick + end)
        w = boxes[a].astype(float).sum(2)
        out = h[a].astype(float)
        tilt = np.arcsin(np.sqrt(np.sum(out[:, 4:6]**2, 1)).clip(0., 1.))
        result['phases'][key] = dict(
            vx=float(out[:, 0].mean()), tilt_deg=float(np.rad2deg(tilt).max()),
            gyro_rms=float(np.sqrt(np.mean(np.sum(out[:, 6:8]**2, 1)))),
            leg_delta_rms=float(np.sqrt(np.mean(out[:, 9]**2))),
            target_delta_rms=float(np.sqrt(np.mean(out[:, 45]**2))),
            torque_rms=float(np.sqrt(out[:, 12:28].mean())),
            torque_peak=float(out[:, 10].max()), abs_power_W=float(out[:, 11].mean()),
            box_peak_N=float(w.max()), box_impulse_Ns=float(w.sum() * .001))
    return result


def check_record(z):
    times = z['wheel_ms']
    active = [t for t in times if t is not None]
    if (len(times) != 4 or (active and (z['ms'] != min(active) or z['wheel'] not in range(4)
            or times[z['wheel']] != z['ms'])) or (not active and any(v is not None for v in
            (z['ms'], z['wheel'])))):
        raise ValueError('Invalid first wheel or contact time')
    expected = set()
    if active:
        tick = z['ms'] // 20
        expected = {name for name, (a, b) in WINDOWS.items() if tick+a >= 0 and tick+b <= 350}
    if set(z['phases']) != expected:
        raise ValueError('Missing or out-of-range impact window')
    for name, p in z['phases'].items():
        if (p.keys() != set(METRICS) or not all(np.isfinite(x) and (x >= 0 or k == 'vx')
                for k, x in p.items()) or p['torque_peak'] < p['torque_rms']-1.e-5
                or name == 'hit' and p['box_peak_N'] < THRESHOLD):
            raise ValueError('Invalid impact measurement')


def evaluate(job):
    spec, domain, policy, known = job
    model = obstacle(spec.height, spec.terrain, spec.start)
    if domain != Domain():
        domain.apply(model)
    stock = b.policy_session(b.POLICY)
    state, obs = prepare(model, stock, domain)
    initial = Initial(model, state, obs, domain, 20)
    size = len(commands(spec))
    tick = round(spec.leadin * 50)
    if size - tick != 350:
        raise ValueError('Expected a seven second approach')
    row = {}
    for role, session in [('official', stock), ('candidate', b.policy_session(policy))]:
        force = np.full((size, 20, 4), np.nan, dtype=np.float32)
        ref, history = rollout(session, spec, model, initial, True, boxes=force)
        if any(ref[k] != known[role][k] for k in ('clear', 'upright', 'action_sha256',
                                                  'state_sha256', 'command_sha256')):
            raise ValueError('Changed approach trajectory ' + spec.name + ' ' + role)
        contact = windows(history[2], force, tick)
        if 'clearance' in known[role]:
            from .approach import clearance
            if clearance(spec, history[0]) != known[role]['clearance']:
                raise ValueError('Different obstacle clearance ' + spec.name + ' ' + role)
        check_record(contact)
        row[role] = dict(**contact, state_sha256=ref['state_sha256'], action_sha256=ref['action_sha256'])
    return spec.name, row


def metadata(paired, doc, axes):
    return dict(approach_sha256=hashlib.sha256(paired.read_bytes()).hexdigest(),
                schedule=doc['meta'], axes=list(axes), threshold_N=THRESHOLD,
                windows={k: list(v) for k, v in WINDOWS.items()})

def compare(report, paired, doc, cases, axes=AXES):
    if report['meta'] != metadata(paired, doc, axes):
        raise ValueError('Changed approach reference or timing')
    names = [x['case'] for x in cases if x['axis'] in axes]
    if set(report['trials']) != set(names) or not names:
        raise ValueError('Incomplete impact comparison')
    rows = []
    for name in names:
        ref = doc['trials'][name]
        trial = report['trials'][name]
        for role in ROLES:
            check_record(trial[role])
            for k in ('action_sha256', 'state_sha256'):
                if trial[role][k] != ref[role][k]:
                    raise ValueError('Changed trajectory digest')
        both = all(ref[k]['clear'] for k in ROLES)
        for phase in WINDOWS:
            row = dict(case=name, axis=name.split('_')[-1], phase=phase, both_clear=both)
            for role in ROLES:
                a = trial[role]
                p = a['phases'].get(phase, {})
                row[role+'_ms'] = a['ms']
                row[role+'_wheel'] = a['wheel']
                row[role+'_available'] = bool(p)
                for k in METRICS:
                    row[role+'_'+k] = p.get(k)
            rows.append(row)
    stats = []
    for axis in ['all', *axes]:
        for phase in WINDOWS:
            for both in (False, True):
                group = [p for p in rows if axis in ('all', p['axis']) and phase == p['phase']
                         and (not both or p['both_clear'])]
                selection = [p for p in group if p['official_available'] and p['candidate_available']]
                stat = dict(axis=axis, phase=phase, both_clear=both, total=len(group), n=len(selection))
                for k in ('ms', *METRICS):
                    for role in ROLES:
                        key = role+'_'+k
                        stat[key] = float(np.mean([p[key] for p in selection])) if selection else None
                    stat['increased_'+k] = sum(p['candidate_'+k] > p['official_'+k] for p in selection)
                stats.append(stat)
    return stats, rows


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('policy', 'paired', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--axes', choices=AXES, nargs='+', default=list(AXES))
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.workers < 1 or len(args.axes) != len(set(args.axes)):
        p.error('Need unique axes and a positive worker count')
    doc = json.loads(args.paired.read_text())
    seed, blocks = doc['meta']['seed'], doc['meta']['blocks']
    _, cases = summarize(doc, args.policy, seed, blocks)
    meta = metadata(args.paired, doc, args.axes)
    specs = [(s, d) for s, d in schedule(seed, blocks) if s.name.split('_')[-1] in args.axes]
    report = dict(meta=meta, trials={})
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / 'summary.json'
    if target.exists():
        if not args.resume:
            raise ValueError('Impact output exists, use --resume to continue')
        report = json.loads(target.read_text())
        if report['meta'] != meta or not set(report['trials']).issubset({s.name for s, _ in specs}):
            raise ValueError('Incompatible impact comparison')

    def save():
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, allow_nan=False) + '\n')
        tmp.replace(target)

    jobs = [(s, d, args.policy, doc['trials'][s.name]) for s, d in specs if s.name not in report['trials']]
    if jobs:
        with mp.get_context('fork').Pool(args.workers) as pool:
            for name, result in pool.imap_unordered(evaluate, jobs):
                report['trials'][name] = result
                n = len(report['trials'])
                if n % 12 == 0:
                    save()
                    print('impact', n, '/', len(specs), flush=True)
    report['trials'] = {s.name: report['trials'][s.name] for s, _ in specs}
    stats, rows = compare(report, args.paired, doc, cases, args.axes)
    save()
    save_csv(args.out / 'aligned.csv', rows)
    save_csv(args.out / 'means.csv', stats)
    for x in stats:
        if x['both_clear']:
            print(x['axis'], x['phase'], x['n'], '/', x['total'], 'matched',
                  *(round(x['candidate_'+k]-x['official_'+k], 4)
                    for k in ('ms', 'gyro_rms', 'leg_delta_rms', 'torque_rms', 'torque_peak') if x['n']))


if __name__ == '__main__':
    main()
