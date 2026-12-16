"""Recalculate the reported metrics from stored simulation records, without running a simulator."""
import cmath
import csv
import hashlib
import json
import math
import struct
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def require(ok, name):
    if not ok:
        raise ValueError(name)


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def read(path):
    return json.loads((ROOT / path).read_bytes())


def table(path):
    with (ROOT / path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def same(actual, expected, key):
    require(math.isclose(actual, float(expected), abs_tol=1e-8, rel_tol=1e-8), key)


def parameters():
    package = read('models/s392a.json')
    assembled = read('experiments/s392a.json')
    require(package['policy_sha256'] == candidate, 'candidate')
    for role, source in assembled['sources'].items():
        path = 'experiments/' + source['file']
        require(digest(path) == source['sha256'], path)
        bank = read(path)
        if role == 'base':
            for field in ('profile', 'holding', 'transition'):
                require(assembled[field] == bank[field], field)
        elif role == 'recovery':
            require(assembled[role] == bank['options'][source['index']], role)
        else:
            option = bank['options'][source['index']]
            require(option['axis'] == ('forward', 'lateral', 'turn').index(role), role)
            values = [struct.unpack('f', struct.pack('f', n))[0] for n in option['values']]
            require(len(values) == len(bank['keys']), role)
            require(dict(zip(bank['keys'], values)) == assembled['parameters'][role], role)
    for field in ('profile', 'parameters', 'transition', 'recovery'):
        require(package[field] == assembled[field], field)
    require(all(package['holding'][k] == v for k, v in assembled['holding'].items()), 'holding')
    print('Verified parameter sources and frozen values.')


def flat():
    info = read('recorded/summary.json')
    require(info['candidate_sha256'] == candidate and info['official_sha256'] == official, 'policies')
    rows = table('recorded/comparison.csv')
    axes = ('linear_x', 'linear_y', 'angular_yaw')
    for role in ('official', 'candidate'):
        for index, label in enumerate(('physical_x', 'physical_y', 'physical_yaw', 'idle')):
            key = role + '-' + label
            points = table('recorded/' + key + '.csv')
            require(len(points) == 501, key)
            for k, point in enumerate(points):
                same(float(point['time_s']), k / 50, key)
                for j, axis in enumerate(axes):
                    same(float(point[axis]), 0.05 if index == j else 0, key)
            z = [complex(float(p['x_m']), float(p['y_m'])) for p in points]
            ang = [float(p['yaw_rad']) for p in points]
            require(all(abs(a-b) < math.pi for a,b in zip(ang, ang[1:])), key)
            world = [(x - z[0]) * cmath.exp(-1j * ang[0]) for x in z]
            turn = [a - ang[0] for a in ang]
            body = [0j]
            for i in range(1, len(ang)):
                step = (z[i] - z[i-1]) * cmath.exp(-0.5j * (ang[i] + ang[i-1]))
                body.append(body[-1] + step)
            trace = info['results'][role][label]
            net = (world[-1].real, world[-1].imag, turn[-1])
            for value, recorded in zip(net, trace['net_in_start_frame']):
                same(value, recorded, key)
            if index == 3:
                print(f'{key}  net x {net[0]*100:.2f} cm')
                continue
            pos = ([p.real for p in body], [p.imag for p in body], turn)[index]
            avg = pos[-1]/10
            row = rows[index]
            require(row['axis'] == axes[index], key)
            same(avg, row[role+'_mean'], key)
            print(f'{key}  mean {avg:+.6f} {row["unit"]}  net {net[index]:+.6f}')
            if role == 'candidate':
                same(net[index], row['net_progress'], key)
                for n, field in ((50, 'min_1s'), (10, 'min_200ms')):
                    same(min((pos[t+n]-pos[t])*50/n for t in range(len(pos)-n)), row[field], key)
                if index == 1:
                    peak = max(map(abs, turn))
                    same(peak, trace['max_abs_yaw_rad'], key)
                    print(f'  yaw peak {math.degrees(peak):.3f} deg, final {math.degrees(turn[-1]):+.3f} deg')


def check_obstacles():
    overview = read('obstacles/summary.json')
    require(digest('obstacles/paired.csv') == overview['output'], 'paired.csv')
    for group in ('terrain', 'approach'):
        name = 'stage392/s392a-' + group + '/summary.json'
        path = 'obstacles/' + name
        require(digest(path) == overview['checksums']['experiments/'+name], name)
        trials = read(path)
        meta = trials['meta']
        require(meta['official_sha256'] == official and meta['candidate_sha256'] == candidate, group)
        pairs = []
        for case in trials['trials'].values():
            a, b = case['official'], case['candidate']
            require(a['command_sha256'] == b['command_sha256'], group)
            if case['spec']['terrain'] == 'flat':
                require(a['clear'] is None and b['clear'] is None, 'flat')
                continue
            pairs.append((a, b))
        base = sum(a['clear'] for a,b in pairs)
        test = sum(b['clear'] for a,b in pairs)
        lost = sum(a['clear'] and not b['clear'] for a,b in pairs)
        stats = overview['counts'][group]
        require([base, test, len(pairs), lost] == [stats[f] for f in ('official','candidate','trials','lost')], group)
        print(f'{group}  factory {base}/{len(pairs)}, s392a {test}/{len(pairs)}, lost {lost}')
    for row in table('obstacles/paired.csv'):
        if row['axis'] != 'all' or row['measurement'] != 'gyro_rms':
            continue
        cond, phase = row['pairs'], row['phase']
        use = [(a,b) for a,b in pairs if a[cond] and b[cond]]
        require(len(use)==int(row['count']), cond)
        x,y = [fmean(p[k]['phases'][phase]['gyro_rms'] for p in use) for k in (0,1)]
        change = 100*(y/x-1)
        same(change,row['change_pct'],phase)
        print(f'  approach  {cond}  n={len(use)}  {phase}  gyro RMS {change:+.2f}%')


if __name__ == '__main__':
    candidate = digest('models/s392a.onnx')
    official = digest('sources/policy.onnx')
    require(candidate == read('selection.json')['sha256'], 's392a')
    require(official == read('models/s392a.json')['original_sha256'], 'factory')
    parameters()
    flat()
    check_obstacles()
    print('Verified existing records. No simulation or hardware test was run.')
