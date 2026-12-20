"""Rebuild the three-axis comparison from the accompanying simulator outputs."""
from pathlib import Path
from statistics import mean
import argparse,csv,json,hashlib
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
V='se56pf'
B='sd60af'
S='official'
A=('x','y','yaw')
Z=('前进','横移','偏航')
def rows(file):
    with (E/file).open(encoding='utf-8')as f:return list(csv.DictReader(f))
def select(records,**kw):
    return [r for r in records if all(r[k]==v for k,v in kw.items())]
def one(records,**kw):
    rr=select(records,**kw)
    if len(rr)!=1:raise ValueError(kw)
    return rr[0]
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def build():
    model=E.parent/'training'/'models'/(V+'.onnx')
    sha=digest(model)
    summary=json.loads((E/'long/summary.json').read_bytes())
    assert summary['models'][V]==sha=='1f7d282b9e676366413d548b73a5a43f3767c84272dba81dac580038da36745f'
    assert summary['settings']['seconds']==180
    table=rows('long/trials.csv')
    held=rows('checked/results/summary.csv')
    cal=rows('calibration/summary.csv')
    phy=rows('physx/summary.csv')
    obstacles=one(rows('obstacles/summary.csv'),suite='all')
    old=rows('obstacles/metrics.csv')
    gait=rows('replay/gait.csv')
    joints=rows('long/aligned.csv')
    titles={S:'原厂',B:B,V:V}
    def make_table(cols,items):
        return '\n'.join('| '+' | '.join(map(str,r))+' |'for r in [cols,['---']+['---:']*(len(cols)-1),*items])
    x=[];y=[];p=[];m=[];t=[];eff=[];brief=[]
    f=float
    for axis,name in zip(A,Z):
        label=name+(' rad/s'if axis=='yaw'else ' cm/s')
        def unit(v):return f'{v:.6f}'if axis=='yaw'else f'{100.*v:.4f}'
        def runs(a):return select(table,tag=a,axis=axis)
        l=runs(V)
        assert len(l)==3 and all(r['nonpositive200']==r['nonpositive1']=='0'for r in l)
        def worst(a):return max(f(r['peak_offset'])for r in runs(a))*1000.
        x.append([label,*[unit(mean(f(r['speed'])for r in runs(a)))for a in [S,B,V]],
                 unit(min(f(r['min200'])for r in l)),f'{worst(B):.2f}',f'{worst(V):.2f}'])
        a=one(held,command=axis,tag=V)
        b=one(held,command=axis,tag=B)
        c=one(cal,axis=axis,actor=V)
        assert int(a['direction'])==int(a['positive1'])==int(a['n'])==320
        assert int(c['positive200'])==int(c['n'])==33 and int(a['warnings'])==int(a['falls'])==0
        y.append([label,unit(f(a['speed'])),a['direction'],a['positive1'],b['positive200'],a['positive200'],
                  unit(f(a['min1'])),unit(f(a['min200']))])
        for k in (B,V):
            h=one(phy,tag=k,axis=axis)
            assert int(h['positive'])==int(h['all1'])==36
            p.append([name,k,unit(f(h['mean'])),h['all1'],h['all200'],h['weak200'],unit(f(h['min200'])),
                      h['increased'],h['worst'],f"{f(h['delta']):+.4f}"])
            g=select(gait,command='physical_'+axis,actor=k)
            assert len(g)==len(runs(k))==3
            def avg(a,key,scale=1.):return f"{mean(f(r[key])for r in a)*scale:.3f}"
            m.append([name,k,avg(runs(k),'sd',1000.),avg(runs(k),'leg_target_second_delta',1000.),
                      avg(g,'leg_delta_rms_rad_s'),avg(g,'gyro_xy_rms_rad_s',1000.),avg(g,'tilt_max_deg')])
        eff.append([name,a['joint'],f"{f(a['worst_aggregate_delta']):+.5f}",c['joint'],f"{f(c['highest_delta']):+.5f}"])
    for k in (B,V):
        z=select(joints,tag=k)
        assert len(z)==144
        for key,dur in [('delta_full',180),('worst_delta_60s',60),('worst_delta_5s',5)]:
            a=max(z,key=lambda r:f(r[key]))
            t.append([k,dur,sum(f(r[key])>0. for r in z),f"{f(a[key]):+.6f}",a['axis'],a['joint']])
    for what,unit in [('tilt_deg','最大倾角 °'),('gyro','角速度指标'),('dv','动作变化指标'),('rms_Nm','扭矩均方根 N·m'),('peak_Nm','峰值扭矩 N·m'),('power_W','功率指标 W')]:
        a=one(old,suite='all',metric=what)
        assert int(a['n'])==1604
        brief.append([unit,*[f'{f(a[k]):.4f}'for k in [S,B,V]],a['higher'],f"{f(a['max_change']):+.4f}"])
    timing=[]
    for host,filename in [('开发机 A','timing-a.csv'),('开发机 B','timing-b.csv')]:
        for k in ('sdk','native'):
            rr=select(rows(ROOT/filename),backend=k,extra_ms='all')
            def cnt(h):return sum(int(r[h])for r in rr)
            assert cnt('releases')==28800 and cnt('n')==48
            timing.append([host,'SDK 默认'if k=='sdk'else '编译版 v2',cnt('skipped'),cnt('pos200'),
                           *[f"{f(one(rr,axis='physical_'+a)['speed'])*(1 if a=='yaw'else 100):.5f}"for a in A]])
    assert [int(obstacles[k])for k in ('count',S,B,V,'upright','lost_to_stock')]==[2064,1604,2044,2044,2064,0]
    return (ROOT/'report.md.in').read_text().format(sha=sha,
        table_long=make_table(['指令','原厂均速',B+' 均速',V+' 均速','最低 200 ms',B+' 偏移 mm',V+' 偏移 mm'],x),
        table_held=make_table(['指令','均速','净方向正确','全程 1 秒正向',B+' 全程 200 ms 正向',V+' 全程 200 ms 正向','最低 1 秒','最低 200 ms'],y),
        table_phy=make_table(['指令','策略','均速','全程 1 秒正向','全程 200 ms 正向','非正向窗口数','最低 200 ms','超原厂项','增量最大关节','增量 N·m'],p),
        table_gait=make_table(['指令','策略','速度标准差','腿目标二阶差分','腿速变化','机身角速度','峰值倾角 °'],m),
        table_eff=make_table(['指令','独立复测关节','相对原厂 N·m','校准复测关节','相对原厂 N·m'],eff),
        table_t=make_table(['策略','时长 s','超原厂项','最大差 N·m','方向','关节'],t),
        table_obs=make_table(['指标','原厂',B,V,'超原厂组数','最大增量'],brief),
        table_time=make_table(['主机','实现','跳过周期','全程 200 ms 正向','前进 cm/s','横移 cm/s','偏航 rad/s'],timing))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    args=ap.parse_args()
    dest=ROOT/'README.md';s=build()
    if args.build:
        with dest.open('x',encoding='utf8')as f:f.write(s)
    if s!=dest.read_text(encoding='utf8'):raise ValueError('comparison mismatch')
    print('Verified paired tables, all three axes and both host schedules.',digest(dest))
