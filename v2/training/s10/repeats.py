"""Compare repeated, condition-matched S10 trials from existing CSV files.

Keep groups separate by condition and measurement. The output is
descriptive. Counts are for numerical comparisons of the recorded values.
No tolerance for motion, appearance or temperature is assumed here.
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

from . import field, motion, temperature

ROLES = ('official', 'candidate')
TYPES = (*motion.AXES, 'gait', 'motor', 'driver')
FIELDS = ('condition', 'pair', 'first', 'kind', *ROLES)
IDLE = ('official_idle', 'candidate_idle')


def records(path):
    seen = set()
    first_by_pair = {}
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if (len(names) != len(set(names)) or set(FIELDS)-set(names)
                or len(set(IDLE).intersection(names)) == 1):
            raise ValueError('Check repeat manifest columns')
        for r in reader:
            if None in r or any(not (r[k] or '').strip() for k in FIELDS):
                raise ValueError(f'Incomplete manifest row {reader.line_num}')
            values = {k: (r.get(k) or '').strip() for k in (*FIELDS, *IDLE)}
            kind = values['kind']
            key = values['condition'], values['pair']
            first = values['first']
            if first not in (*ROLES, 'unknown') or kind not in TYPES:
                raise ValueError(f'Unknown order or kind at row {reader.line_num}')
            if (key, kind) in seen:
                raise ValueError(f'Duplicate {kind} trial {key}')
            if key in first_by_pair and first_by_pair[key] != first:
                raise ValueError(f'Inconsistent order in trial {key}')
            seen.add((key, kind))
            first_by_pair[key] = first
            count = sum(bool(values[k]) for k in IDLE)
            if count == 1 or (count and kind not in motion.AXES):
                raise ValueError('Matching idle files belong to motion trials only')
            files = {k: path.parent/values[k] for k in (*ROLES, *IDLE) if values[k]}
            if not all(f.is_file() for f in files.values()):
                raise ValueError(f'Missing measurements for {kind} trial {key}')
            yield {k: values[k] for k in FIELDS[:4]}, files


def evaluate(meta, files):
    kind = meta['kind']
    a, b = (files[k] for k in ROLES)
    alerts = []
    values = []
    def pair(metric, x, y, joint=''):
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError('Unexpected non-finite measurement')
        values.append(dict(**meta, joint=joint, metric=metric, official=float(x),
                           candidate=float(y), delta=float(y-x)))

    if kind in motion.AXES:
        i = motion.AXES.index(kind)
        unit = 'rad_s' if i == 2 else 'm_s'
        data = motion.compare(a, b, i, *(files.get(k) for k in IDLE))
        seconds = data['official']['seconds']
        for metric in ('body_mean', 'early_mean', 'steady_mean'):
            pair(metric+'_'+unit, *(data[k][metric][i] for k in ROLES))
        pair('net_in_start_frame_'+('rad' if i == 2 else 'm'),
             *(data[k]['net_in_start_frame'][i] for k in ROLES))
        pair('max_deviation_m', *(data[k]['max_deviation_m'] for k in ROLES))
        distance='rad' if i==2 else 'm'
        pair('entry_backslide_'+distance,*(data[k]['entry_backslide'] for k in ROLES))
        if all('min_rolling_second' in data[k] for k in ROLES):
            pair('min_rolling_second_'+distance,*(data[k]['min_rolling_second'] for k in ROLES))
        if IDLE[0] in files:
            for metric in ('idle', 'difference_from_idle'):
                pair(metric+'_'+unit, *(data[k][metric]['body_mean'][i] for k in ROLES))
    elif kind == 'gait':
        data = field.gait(a, b)
        seconds = data['compared_s']+data['remaining_s']
        for metric in data['official']:
            pair(metric, *(data[k][metric] for k in ROLES))
        for k in ROLES:
            if data['sources'][k]['gaps_over_period']:
                alerts.append(k+'_gait_gap_over_20ms')
    else:
        data = temperature.compare(a, b)
        seconds = data['duration_s']
        for k in ROLES:
            flags = data['data_checks'][k]
            if flags['constant_joints']:
                alerts.append(k+'_constant_channels')
            if flags['matches_sdk_constant_degC'] is not None:
                alerts.append(k+'_matches_sdk_constant')
        for name, row in data['joints'].items():
            for metric in ('start', 'peak', 'rise', 'peak_rise', 'mean_rise'):
                pair(metric+'_degC', row['official'][metric], row['candidate'][metric], name)

    digests = {k: field.digest(f) for k, f in files.items()}
    if digests['official'] == digests['candidate']:
        alerts.append('identical_pair_contents')
    detail = dict(**meta, seconds=float(seconds), hashes=digests, alerts=alerts, data=data)
    return detail, values


def summarize(rows):
    buckets = collections.defaultdict(list)
    for r in rows:
        key = r['condition'], r['kind'], r['joint'], r['metric']
        buckets[key].append(r)
    out = []
    for (condition, kind, joint, metric), samples in sorted(buckets.items()):
        d = np.array([v['delta'] for v in samples])
        stats = dict(condition=condition, kind=kind, joint=joint, metric=metric, n=len(d))
        for k in ROLES:
            stats[k+'_mean'] = float(np.mean([r[k] for r in samples]))
            order = [r['delta'] for r in samples if r['first'] == k]
            stats[k+'_first_n'] = len(order)
            stats[k+'_first_mean_delta'] = float(np.mean(order)) if order else None
        out.append(dict(**stats, delta_mean=float(d.mean()), delta_median=float(np.median(d)),
                        delta_sd=float(d.std(ddof=1)) if len(d) > 1 else None,
                        delta_min=float(d.min()), delta_max=float(d.max()),
                        largest_delta_pair=samples[int(np.argmax(d))]['pair'],
                        increased=int((d > 0).sum()), decreased=int((d < 0).sum())))
    return out


def compare(manifest, obstacles=None):
    groups = collections.defaultdict(list)
    histories, pairs = [], []
    sources = collections.defaultdict(list)
    for meta, files in records(manifest):
        detail, metrics = evaluate(meta, files)
        groups[meta['condition'], meta['kind']].append(detail)
        histories.append(detail)
        for role in ROLES:
            sources[detail['hashes'][role]].append(dict(**meta, role=role))
        pairs.extend(metrics)
    if not histories:
        raise ValueError('No paired measurements in manifest')
    checks = []
    for (condition, kind), rows in sorted(groups.items()):
        s = [r['seconds'] for r in rows]
        if max(s)-min(s) > 1.e-6:
            raise ValueError(f'Different durations in {condition} {kind}. Split the conditions')
        order = collections.Counter(r['first'] for r in rows)
        info = dict(condition=condition, kind=kind, n=len(rows), seconds=s[0],
                    order=dict(order), both_orders=all(order[k] for k in ROLES),
                    flagged=[r['pair'] for r in rows if r['alerts']])
        if kind in motion.AXES:
            info['with_idle'] = sum('idle' in r['data']['candidate'] for r in rows)
            for role in ROLES:
                info[role+'_nonpositive'] = [r['pair'] for r in rows
                                             if not r['data'][role]['signed_motion_positive']]
        elif kind == 'gait':
            info['distinct_command_grids'] = len({r['data']['command_grid_sha256'] for r in rows})
        else:
            # Retain the joint and trial of the maximum simultaneous
            # difference instead of averaging it across actuators.
            peak, name, trial, when = max(
                (v['delta']['max_rise_gap'], j, r['pair'], v['delta']['at_s'])
                for r in rows for j, v in r['data']['joints'].items())
            info['largest_rise_gap'] = dict(degC=peak, joint=name, pair=trial, at_s=when)
        checks.append(info)
    report = dict(manifest_sha256=field.digest(manifest), groups=checks,
                  absent_kinds=sorted(set(TYPES)-{r['kind'] for r in histories}),
                  repeated_contents={k: v for k, v in sources.items() if len(v) > 1},
                  trials=histories, statistics=summarize(pairs))
    if obstacles is not None:
        report['obstacles'] = field.obstacles(obstacles)
    return report, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--obstacles', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result, pairs = compare(args.manifest, args.obstacles)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/k).exists() for k in ('report.json', 'trials.csv', 'summary.csv')):
        p.error('Choose a new output directory to keep the previous comparison')
    for file, data in [('trials.csv', pairs), ('summary.csv', result['statistics'])]:
        with (args.out/file).open('x', encoding='utf-8-sig', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (args.out/'report.json').write_text(text+'\n', encoding='utf-8')
    for row in result['groups']:
        print(json.dumps(row, ensure_ascii=False))
    print('Unreported types', result['absent_kinds'])
    print('Repeated source digests', len(result['repeated_contents']))


if __name__ == '__main__':
    main()
