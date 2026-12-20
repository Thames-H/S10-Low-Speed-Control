"""Offline training, parameter selection and ONNX checks for se56pf.

Python -m experiments.reproduce build|train|compose|export
"""
import argparse,json,os,subprocess,sys,hashlib,runpy
from pathlib import Path
P=Path('experiments')
R=Path('reference')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def command(*args):
    print('+',' '.join(map(str,args)),flush=True)
    subprocess.run(list(map(str,args)),check=True)
def run(name,*args):
    command(sys.executable,'-B','-m','experiments.'+name,*args)
def fit_path():
    import s10
    s10.__path__.insert(0,str((P/'riseB00').resolve()))
    import s10.transition
    assert Path(s10.transition.__file__).resolve()==(P/'riseB00/transition.py').resolve()
def build(a):
    code='c69'
    fit_path()
    command('bash','build.sh')
    command('bash','build_runner.sh')
    command('bash','experiments/build419.sh')
    run('make630')
    run('record917')
    command('g++','-std=c++17','-fPIC','-shared','-O2','-Wall','-Wextra','-Werror',
            '-isystem','sources/sdk-ort/include','experiments/native613.cc','-ldl','-o','build/native613.so')
    import torch,onnxruntime as ort
    from .single606 import graph
    from . import axis759 as accel
    from .native613 import Engine
    torch.set_num_threads(1)
    folder=P/('stage'+code);folder.mkdir(exist_ok=True,parents=True)
    target=folder/(code+'a')
    if target.exists():raise FileExistsError(target)
    source=graph()
    (folder/'dev.onnx').write_bytes(source)
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    cfg.optimized_model_filepath=str(folder/'fast.onnx')
    ort.InferenceSession(source,cfg,providers=['CPUExecutionProvider'])
    accel.C=folder;accel.build(folder/'fast.onnx',target,'1')
    accel.Engine=Engine;accel.check(target,4,85)

    print('Local engine and simulation built and checked',flush=True)

def compose(a):
    out=Path(a.out)
    out.mkdir(parents=True)
    f=out/'se56p.json'
    opts=['--output',f,'--forward',R/'e37a.json',10,'--turn',R/'e42a.json',21,
            '--lateral',R/'e13b.json',16,'--recovery',P/'stage446/a58c/bank.json',15,
            '--slow_lateral',P/'stageb49/b49d.json',14,'--sequence',P/'stage953/961b.json',5]
    run('projectD34',*opts)
    run('projectD34',*opts,'--verify')
    assert f.read_bytes()==(R/'se56p.json').read_bytes()
    if sha('models/se56pf.onnx')!=read('models/se56pf.json')['policy_sha256']:raise ValueError('policy')
    print('All selected parameters match',sha(f),flush=True)
def export(a):
    out=Path(a.out)
    if not(out/'se56p.json').exists():compose(a)
    assert (out/'se56p.json').read_bytes()==(R/'se56p.json').read_bytes()
    command(sys.executable,'-B','-m','s10.export','--params',out/'se56p.json','--transition','--profile','smooth','--out',out/'eager.onnx')
    run('parallel967','--policy',out/'eager.onnx','--out',out/'rebuilt.onnx','--deduplicate','--traces','results/official-flat','results/s25a-flat')
    assert sha(out/'rebuilt.onnx')==read('models/se56p.json')['policy_sha256']
    run('outer690',out/'rebuilt.onnx',out/'compact.onnx')
    assert sha(out/'compact.onnx')==sha('models/se56pf.onnx')
    print('Both ONNX files reproduced byte for byte.',sha(out/'compact.onnx'),flush=True)
def check_axis(axis):
    trial,label,index={'x':('e37a','forward',10),'y':('e13a','lateral',14),'yaw':('e42a','turn',21)}[axis]
    path=P/('stage'+trial[:3])/(trial+'.json')
    actual=read(path)
    ref=read(R/(trial+'.json'))
    assert actual['keys']==ref['keys']
    assert len(actual['options'])==len(ref['options'])
    mismatch=[j for j,(x,y)in enumerate(zip(actual['options'],ref['options']))if x['values']!=y['values']]
    if mismatch:raise RuntimeError(('Local fit differs from reference',axis,mismatch))
    print('Frozen bank reproduced',axis,len(actual['options']),'rows. Selected',trial,index,flush=True)
    if axis=='y':
        target=P/'stagee13/e13b.json'
        if not target.exists():run('bankE13')
        run('bankE13','--verify')
        assert read(target)['options']==read(R/'e13b.json')['options']
        print('Lateral projection verified, row 16',flush=True)
def train(a):
    if not(P/'stagec69/c69a/model.so').is_file():raise FileNotFoundError('Build the local training engine first.')
    recipe={'x':('corridorE37','e37a',5,['--width','3','--gens','1','--seconds','27','--final','4']),
            'y':('steadyE13','e13a',7,['--smoke']),'yaw':('refineE42','e42a',7,['--pilot'])}
    module,trial,default,small=recipe[a.axis]
    name=trial if not a.smoke else trial[:-1]+'q'
    folder=P/('stage'+trial[:3])
    if (folder/name).exists()or(folder/(name+'.json')).exists():raise FileExistsError('Use a fresh working copy for each repeated fit.')
    workers=a.workers if a.workers else default
    fit_path()
    sys.argv=['experiments.'+module,name,'--workers',str(workers)]+(small if a.smoke else [])
    print('Run',*sys.argv,flush=True)
    runpy.run_module('experiments.'+module,run_name='__main__',alter_sys=True)
    if a.smoke:
        assert len(read(folder/(name+'.json'))['options'])>1
        print('Abbreviated fit only',a.axis,flush=True)
    else:check_axis(a.axis)
def check(a):
    for axis in ('x','y','yaw'):check_axis(axis)
    print('Full reference match',flush=True)
def main():
    if not __debug__:raise RuntimeError('Run Python without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['build','compose','export','train','check'])
    p.add_argument('--axis',choices=['x','y','yaw'],default='y')
    p.add_argument('--out',default='rebuild')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--workers',type=int)
    a=p.parse_args()
    if a.workers is not None and a.workers<1:p.error('workers must be positive')
    globals()[a.task](a)
if __name__=='__main__':main()
