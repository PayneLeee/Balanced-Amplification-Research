"""生成机制消融、敏感性分析及三项归档审计，输出 UTF-8 CSV。"""
from pathlib import Path
import csv,json,sys,math
import numpy as np
root=Path(__file__).resolve().parents[1]
archive=root/'01_论文与答辩'
out=root/'results'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'02_核心代码与复现'))
from exp01_theory_phase_and_bode.run_bode_pole_zero_analysis import eval_zoh_rk2_discrete_transfer
def read(pattern):
    with next(archive.glob(pattern)).open(encoding='utf-8-sig') as f:
        return json.load(f) if pattern.endswith('.json') else list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def ablate():
    # DC 归一。固定分母，加入或移除同一零点。状态 x 为二阶低通输出，v=x'。
    freq=np.array([2,4,6,8,10])
    s=2j*np.pi*freq
    effects=[]; traces=[]
    for key,a,b in [('BA',2.16/.06,1.16/.06**2),('IIR2',23.8,196)]:
        for z in [False,True]:
            tz=.06/3.52 if z else 0
            A=np.array([[0.,1.],[-b,-a]]);B=np.array([0.,b]);C=np.array([1.,tz])
            hc=b*(1+tz*s)/(s*s+a*s+b)
            hd=eval_zoh_rk2_discrete_transfer(A,B,C,2*np.pi*freq)
            # 解析实极点或共轭极点之和，求 +1 稳态切至 -1 后首次过零。
            p,q=np.roots([1,a,b]).astype(complex)
            def y(t):return (-1+2*((1+tz*p)*q*np.exp(p*t)-(1+tz*q)*p*np.exp(q*t))/(q-p)).real
            t=np.linspace(0,0.5,501)
            j=np.flatnonzero(y(t)<=0)[0];lo,hi=t[j-1],t[j]
            for _ in range(40):
                mid=(lo+hi)/2
                if y(mid)>0:lo=mid
                else:hi=mid
            for f,g,k in zip(freq,hc,hd):
                effects.append(dict(poles=key,zero=int(z),Hz=f,phase_deg=np.angle(g,deg=True),
                  mag=abs(g),discrete_mag=abs(k),discrete_phase_deg=np.angle(k,deg=True),cross_ms=mid*1000))
            for u,v in zip(t,y(t)):traces.append(dict(poles=key,zero=int(z),ms=round(u*1000),value=v))
    save('ablation',effects);save('step',traces)
def audit():
    data=read('tables/Table3*offline*.csv')
    canon=read('tables/Table3*canonical*.csv')
    fields=('mode','regime','target_far_per_min','speed','model')
    def key(row):return tuple(row[k] for k in fields)
    lookup={key(r):r for r in data}
    assert len(lookup)==len(data)==len(canon)==len({key(r) for r in canon})==810
    compare=[]
    for r in canon:
        old=lookup[key(r)]
        assert float(r['hits'])+float(r['misses'])==float(r['event_count'])==float(old['event_count'])
        assert abs(1200*float(r['false_alarms'])/float(r['negative_frames'])-float(r['far_per_min']))<1e-9
        assert abs(float(r['misses'])/float(r['event_count'])-float(r['miss_rate']))<1e-9
        if float(r['hits']):
            assert abs(float(r['hit_delay_sum_frames'])/float(r['hits'])-float(r['hit_only_latency_frames']))<1e-9
        compare.append(dict({k:r[k] for k in fields},legacy_latency_ms=old['latency_ms'],legacy_far=old['far_per_min'],legacy_misses=old['miss_count'],archive_hit_only_ms=float(r['hit_only_latency_frames'])*50 if r['hit_only_latency_frames'] else '',archive_far=r['far_per_min'],archive_misses=r['misses']))
    save('scoring_comparison',compare)
    print('归档两种评分口径逐行匹配',len(compare))
    save('calibration',[r for r in data if r['model'] in ('BA','IIR2','EMA','Raw','SNA','FNA')])
    for r in data:
        assert abs(1200*float(r['false_count'])/float(r['effective_frames'])-float(r['far_per_min']))<1e-9
        assert abs(float(r['miss_count'])/float(r['event_count'])-float(r['miss_rate']))<1e-9
    # 图4 两个速度均为20初态，低速由合计减高速。
    d=read('figures/Fig4*csv');tr=[]
    for r in d:
        if r['condition']!='Prefetch Exp 4B' or r['panel']!='B':continue
        x=next(v for v in d if v['condition']==r['condition'] and v['base_mode']==r['base_mode'] and v['panel']=='F')
        total=round(40*float(r['success_rate']));h=round(float(x['success_percent'])/5)
        assert int(r['episodes'])==40 and 0<=total-h<=20
        tr.append(dict(mode=r['base_mode'],low=total-h,high=h,total=total,calls_per_sim_s=x['aggregate_calls_per_simsecond']))
    save('triggers',tr)
    v=read('tables/Table5*summary.json')['groups']['clean']
    high={r['mode']:r['metrics'] for r in v if r['speed']==.09}
    b=round(high['BA-FF']['success_rate']['value']*20)
    pairs=[]
    for r in read('tables/Table5*paired*.json')['clean']:
        if r['first']!='BA-FF' or r['speed']!=.09:continue
        m=r['exact_mcnemar'];w,l=m['wins'],m['losses'];n=w+l
        p=min(1,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
        assert abs(p-m['p_two_sided'])<1e-10
        assert b-w+l==round(high[r['reference']]['success_rate']['value']*20)
        pairs.append(dict(reference=r['reference'],both=b-w,BA_only=w,other_only=l,neither=20-b-l,McNemar=p))
    save('paired_success',pairs)
    servo=read('tables/Table6*groups.csv'); ps=read('tables/Table6*paired*.csv')
    lookup={(r['condition'],r['model']):r for r in servo}
    assert len(lookup)==32 and all(int(r['episodes'])==20 for r in servo)
    diff=[]
    for r in ps:
        k=r['metric'];c=r['condition'];ref=r['reference_condition'] or c
        if c=='interaction':
            def d(tag):
                ctx=next(v for v,m in lookup if v.startswith(tag))
                return float(lookup[ctx,r['model']][k])-float(lookup[ctx,r['reference']][k])
            x=d('Q4')-d('Q3')-d('Q1a')+d('Q2')
        else:
            x=float(lookup[c,r['model']][k])-float(lookup[ref,r['reference']][k])
        assert abs(x-float(r['difference']))<1e-7,(r,x)
        if r['kind']=='within_condition' and r['reference']=='IIR2_scaled' and k=='post_rev_rmse_mm':diff.append(r)
    assert len(diff)==5
    save('servo_contrasts',diff)
    print('已核对表3行数、表6配对均值差数',len(data),len(ps))
if __name__=='__main__':ablate();audit()
