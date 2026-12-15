"""平衡放大项目的独立复核。Python 3.10+ 与 NumPy，使用当前发行包。差分系数写入 results/equivalence.json。"""
import csv
import json
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
src = root / '02_核心代码与复现'
paper = root / '01_论文与答辩'
sys.path.insert(0, str(src.resolve()))
from core.models import FrozenTemporalModel, DIRECTION_VECTORS as D, LOCKED_DIRECTION_GAIN as G
from core.readout_channels import decode_adc_4bit_servo_step
from exp01_theory_phase_and_bode.run_ei_phase_diagram import run_phase_diagram
from exp02_offline_2x2_perception.canonical_metrics import score_reversal_detections
from exp02_offline_2x2_perception.run_quadrant2_3_no_readout_noise import verify_zero_noise_scale_invariance
from exp02_offline_2x2_perception.run_quadrant1_4_readout_and_spiking import run_spiking_channel_unit_checks
from exp02_offline_2x2_perception.run_nonlinear_nr_ssn_ablation import evaluate_nr_ssn_contrast_compression
from exp03a_embodied_vla_pi05.run_gate_b_discrete_replan import verify_zero_hold_prefetch_scheduler

def read(pattern):
    path = next(paper.glob(pattern))
    with path.open(encoding='utf-8-sig') as file:
        return json.load(file) if path.suffix=='.json' else list(csv.DictReader(file))

def check_models():
    # 用差分模式 d 和兴奋模式 E 写出 2x2 状态，随后消去隐状态，得到标量二阶差分式。
    h = .05 / 20 / .06
    A = np.array([[-1.,0.,.75],[3.36,-1.16,1.],[0.,0.,0.]])
    T = np.linalg.matrix_power(np.eye(3)+h*A+h*h*(A@A)/2,20)
    F, b = T[:2,:2], T[:2,2]
    a1,a2 = np.trace(F),-np.linalg.det(F)
    b0,b1 = b[1], (F@b)[1]-a1*b[1]
    alpha = 1-(1-h+h*h/2)**20
    print('BA 差分系数 a1, a2, b0, b1', *map(float,(a1,a2,b0,b1)), 'FNA 等效 EMA alpha',alpha)
    rng = np.random.default_rng(20261214)
    flow = np.vstack((np.tile([1.,0.],(30,1)), np.tile([-1.,0.],(30,1)),rng.normal(size=(240,2))))
    U = np.maximum(flow@D.T,0.)
    x = U@D
    reference = np.zeros_like(x)
    ema = np.zeros(16)
    ba, fna = FrozenTemporalModel('BA'), FrozenTemporalModel('FNA')
    err_ba,err_fna = [],[]
    for t,u in enumerate(U):
        reference[t] = a1*reference[t-1]+a2*reference[t-2]+b0*x[t]+(b1*x[t-1] if t else 0.)
        ema = (1-alpha)*ema+alpha*u
        err_ba.append(np.max(abs(ba.step(u)@D-reference[t])))
        err_fna.append(np.max(abs(fna.step(u)-G*ema)))
    assert max(err_ba)<1e-11 and max(err_fna)<1e-11
    print('合成流最大绝对误差 BA群体向量、FNA通道',float(max(err_ba)),float(max(err_fna)))
    p = np.array([[1.,0.],[1.,0.],[-1.,0.]])
    print('不同光流聚合所得Raw向量',np.maximum(p@D.T,0).mean(0)@D, np.maximum(np.median(p,axis=0)@D.T,0)@D)
    fs = 16.011832173866416
    def adc(v,g,s):
        return decode_adc_4bit_servo_step(v,g,v_full_scale=s,delta_q=s/7)[0]
    v = rng.uniform(-10,10,(10000,2))
    err_adc=float(np.max(abs(adc(v*G,G,fs)-adc(v,1,fs/G))))
    assert err_adc<1e-12
    info=dict(seed=20261214,a1=float(a1),a2=float(a2),b0=float(b0),b1=float(b1),alpha=float(alpha),max_error_BA=float(max(err_ba)),max_error_FNA=float(max(err_fna)),max_error_ADC=err_adc)
    (root/'results').mkdir(exist_ok=True)
    (root/'results/equivalence.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('ADC 前置放大与缩量程数值差',np.max(abs(adc(v*G,G,fs)-adc(v,1,fs/G))))

def check_theory():
    with tempfile.TemporaryDirectory() as tmp:
        out = run_phase_diagram(Path(tmp))
    print('代码网格、线性失稳、大增长',out['grid_points'],out['linearly_unstable_count'],out['large_growth_count'])
    print('旧版正文所述网格线性失稳数',sum(int(j*(.8-1.05*k)/2>=1) for j in np.linspace(1,10,19) for k in np.linspace(0,1,21)))
    figure = [r for r in read('figures/Fig1*.csv') if r['panel']=='D']
    print('图源坐标',[(min(v),max(v),len(v)) for v in ({float(r[k]) for r in figure} for k in ('J','kappa_I'))])
    freq = read('tables/Table2*curves.csv')
    for f in (2,4,6,8,10):
        h = {r['model']:r for r in freq if float(r['frequency_Hz'])==f}
        s = 2j*np.pi*f
        ba = (.06*s+3.52)/((.06*s+1)*(.06*s+1.16))/(3.52/1.16)
        iir = 196/(s*s+23.8*s+196)
        z = 'ZOH_RK2_normalized_magnitude'
        print(f,'Hz 连续相位差、仅零点贡献、连续及离散幅比',np.angle(ba/iir,deg=True),np.angle(.06*s+3.52,deg=True),abs(ba/iir),float(h['BA'][z])/float(h['IIR2'][z]))

def check_data():
    sign = np.ones(60)
    sign[:30] = -1
    print('全零输入，阈值0与正阈值',score_reversal_detections(np.zeros((60,2)),np.array([1.,0.]),sign,np.array([30]),np.array([0.,.001])))
    for key in ('Table4A*','Table4B*offline*'):
        rows = read('tables/'+key+'.json')['groups']
        print(key,len(rows),'零阈值行',sum(r['threshold']==0 for r in rows))
        for r in rows:
            if r['regime']=='clean' and r.get('M')=='5' and r['speed']=='pooled' and r['target_far_per_min']==1.5:
                b = r['budgets']
                print(r['model'],'阈值、负通道率、整流/限幅失真',r['threshold'],b['negative_channel_fraction'],b['distortion_rmse_vs_unbounded_vector'])
    data = read('tables/Table3*offline*.csv')
    for r in data:
        if r['regime']=='clean' and r['speed']=='pooled' and r['target_far_per_min']=='0.5' and r['model'] in ['BA','EMA','IIR2','Raw']:
            print(r['mode'],r['model'],r['threshold'],r['latency_ms'],r['miss_rate'],r['far_per_min'])
    for r in read('tables/Table5*paired*.json')['clean']:
        if r['first']=='BA-FF' and r['speed']==.09:
            print(r['reference'],r['exact_mcnemar'],r['metrics']['success_rate']['ci95'])
    rows = read('tables/Table6*groups.csv')
    print('臂数与回合数',len(rows),sum(int(r['episodes']) for r in rows))
    print('BA 减对照，依次为反转 RMSE、过冲、15/20 mm 达标率差、末端 jerk、平均发放率差')
    for cond in sorted({r['condition'] for r in rows}):
        data = {r['model']:r for r in rows if r['condition']==cond}
        for ref in ('IIR2','IIR2_scaled','FNA'):
            print(cond,ref,*[round(float(data['BA'][k])-float(data[ref][k]),4) for k in ('post_rev_rmse_mm','post_rev_overshoot_mm','lockon_15mm_pct','lockon_20mm_pct','eef_jerk_mps3','expected_spike_mean_Hz')])
    for r in read('figures/Fig5*csv'):
        if r['panel']=='F' and float(r['time_s']) in (.05,.10):
            print(r['time_s'],r['mode'],r['mean_old_direction_displacement_mm'],r['windows'])

if __name__=='__main__':
    check_models()
    check_data()
    print(verify_zero_noise_scale_invariance(),run_spiking_channel_unit_checks())
    print(verify_zero_hold_prefetch_scheduler(),evaluate_nr_ssn_contrast_compression())
    check_theory()
