"""Compare two supplied S10 temperature logs. Offline CSV only. No estimation.

The caller is responsible for verifying that the robot, surface, load,
ambient conditions and command sequence were the same. Columns are time_s
and the 16 SDK joint names. Joint readings must be in degrees Celsius.
"""
import argparse,csv,json
from pathlib import Path
import hashlib
import numpy as np

NAMES=[f'{leg}_{part}_joint' for leg in ('fl','fr','hl','hr') for part in ('hipx','hipy','knee','wheel')]
def load(file):
    with Path(file).open('r',encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f)
        fields=['time_s']+NAMES
        if not rows.fieldnames or len(set(rows.fieldnames))!=len(rows.fieldnames) or set(fields)-set(rows.fieldnames):
            raise ValueError('Missing or duplicate sensor columns in '+str(file))
        a=np.asarray([[float(r[k]) for k in fields] for r in rows],dtype=float)
    if len(a)<2 or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0):
        raise ValueError('Expected finite data with strictly increasing timestamps in '+str(file))
    return a[:,0]-a[0,0],a[:,1:]

def compare(official,candidate):
    ta,a=load(official);tb,b=load(candidate)
    if abs(ta[-1]-tb[-1])>1e-6:raise ValueError('Use matched time windows of equal duration')
    t=np.unique(np.r_[ta,tb])
    record=dict(units='degC',duration_s=float(t[-1]),official_samples=len(a),candidate_samples=len(b),
                max_sample_interval_s=[float(np.diff(x).max()) for x in (ta,tb)],
                source_sha256=[hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (official,candidate)],
                joints={})
    # The reference SDK MuJoCo bridge fills every motor with 40 C and
    # every driver with 45 C. Flag that pattern without discarding genuine
    # short records from coarse or slowly updating temperature sensors.
    record['data_checks']={}
    for role,values in (('official',a),('candidate',b)):
        flat=np.ptp(values,axis=0)==0.
        dummy=next((v for v in (40.,45.) if np.all(values==v)),None)
        record['data_checks'][role]=dict(constant_joints=[NAMES[i] for i in np.flatnonzero(flat)],
                                         matches_sdk_constant_degC=dummy)
    record['same_file_contents']=record['source_sha256'][0]==record['source_sha256'][1]
    record['max_abs_start_gap_degC']=float(np.abs(a[0]-b[0]).max())
    for i,name in enumerate(NAMES):
        aa=np.interp(t,ta,a[:,i]);bb=np.interp(t,tb,b[:,i])
        def summary(x):
            return dict(start=x[0],end=x[-1],peak=x.max(),rise=x[-1]-x[0],peak_rise=x.max()-x[0],
                        mean_rise=np.trapz(x-x[0],t)/t[-1])
        first=summary(aa);second=summary(bb)
        delta={k:float(second[k]-first[k]) for k in first}
        diff=(bb-bb[0])-(aa-aa[0])
        delta.update(max_rise_gap=float(diff.max()),at_s=float(t[diff.argmax()]))
        record['joints'][name]=dict(official=first,candidate=second,delta=delta)
    record['positive_differences']={metric:[name for name,row in record['joints'].items() if row['delta'][metric]>0.]
                                    for metric in ('peak','rise','peak_rise','mean_rise','max_rise_gap')}
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template',type=Path)
    p.add_argument('--official',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.template:
        args.template.parent.mkdir(parents=True,exist_ok=True)
        with args.template.open('x',newline='') as f:
            csv.writer(f).writerow(['time_s',*NAMES])
        return
    if not (args.official and args.candidate and args.out):
        p.error('Specify --template or --official, --candidate and --out')
    values=compare(args.official,args.candidate)
    for role,item in values['data_checks'].items():
        if item['matches_sdk_constant_degC'] is not None:
            print('WARNING',role,'matches the constant SDK simulation reading. Verify the source.')
        elif item['constant_joints']:
            print('Check constant temperature channels',role,item['constant_joints'])
    if values['same_file_contents']:print('WARNING both input files have identical contents')
    for k,v in values['joints'].items():
        d=v['delta']
        print(k,'peak temperature difference',round(d['peak'],3),'final rise difference',round(d['rise'],3),
              'largest rise difference',round(d['max_rise_gap'],3),'at',round(d['at_s'],3))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(values,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
