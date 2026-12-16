"""Rebuild the selected S10 ONNX from the pinned inputs. All work is local.

Run from the package directory. A fresh output directory is required to
protect the reference weights and the measurements attached to them.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('rebuilt'))
    parser.add_argument('--policy',type=Path,default=Path('models/s10_low_speed.onnx'))
    parser.add_argument('--traces',type=Path,nargs='+',
                        default=[Path('results/official-flat'),Path('results/final-flat')])
    args=parser.parse_args()
    params=args.policy.with_suffix('.json')
    meta=json.loads(params.read_text())
    expected=meta['policy_sha256']
    if expected!=digest(args.policy) or meta['original_sha256']!=digest(Path('sources/policy.onnx')):
        parser.error('Reference weights or SDK source have changed')
    if not meta.get('transition') or not meta.get('shortcut',{}).get('deduplicate'):
        parser.error('Expected the optimized transition policy')
    for folder in args.traces:
        if not any(folder.glob('*.npz')):
            parser.error('Missing replay inputs in '+str(folder))
    args.out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',S10_RUNTIME='python',PYTHONDONTWRITEBYTECODE='1')
    def run(module,*words):
        subprocess.run([sys.executable,'-u','-B','-m','s10.'+module,*map(str,words)],env=env,check=True)
    raw=args.out/'eager.onnx'
    model=args.out/args.policy.name
    if model==raw:parser.error('Use a distinct name for the selected model')
    run('export','--transition','--params',params,'--out',raw)
    run('branch','--policy',raw,'--out',model,'--deduplicate','--traces',*args.traces)
    actual=digest(model)
    rebuilt=json.loads(model.with_suffix('.json').read_text())
    if actual!=expected or actual!=rebuilt['policy_sha256']:
        raise RuntimeError(f'ONNX byte mismatch. Reference {expected}, rebuilt {actual}')
    for key in ('parameters','holding','recovery','leg_grid','profile','opset','sdk_interface'):
        if rebuilt.get(key)!=meta.get(key):
            raise RuntimeError('Different settings in '+key)
    print('Verified identical policy',actual,'using',rebuilt['shortcut']['samples'],'inputs')


if __name__=='__main__':
    main()
