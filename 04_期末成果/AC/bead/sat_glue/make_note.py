from export import *
t=pd.read_csv('more/summary.csv')
r=t.pivot(index='case',columns='model',values='rmse')
a=t.pivot(index='case',columns='model',values='cover')
d=pd.read_csv('more/paired.csv')
text=['本次固定补偿系数为 1，新取 32 条工件。基准异常为每秒一帧、该帧约三分之一局部点共同错移 30 像素，其余工况一次只改变一个量。下表单位为毫米，越小越好。最后两行不含人工异常，用于检查真实移动与编码增强。','',
'|工况|四状态|16 方向饱和|先平均再 16 方向饱和|四状态输入限幅|四状态输出限幅|中位数再四状态|','|---|---:|---:|---:|---:|---:|---:|']
for k in ['clean','base','half_rate','double_rate','frac16','frac12','amp5','amp10','amp15','amp20','amp40','speed','gain4']:
    text.append('|'+CN[k]+'|'+''.join(f'{r.loc[k,m]:.3f}|' for m in ['BA4','BA16','BA16_mean','BA4_pre','BA4_post','BA4_median']))
text+=['','输入与输出限幅都对二维运动向量直接限制模长，不改变方向。采用 16 方向模型在匀速水平运动时恰好触顶的临界输入 2.993 像素/帧，在原相机标定下约为 30 毫米/秒。该值来自稳态方程，未按测试表现挑选。输入限幅先把局部光流合成平均向量，截断模长，再更新四个状态。输出限幅待四状态更新后才截断当帧的估计，已经写入历史的异常仍会影响后续运动。单独设置的开发阈值对照中，输入与输出的最佳阈值分别为 2.5 与 2.0 像素/帧，来自开发基准异常的 15 个预定候选，随后不随工况修改。','','基准局部异常下的完整对照如下。各组使用相同控制参数，实际急动度会不同。偏差差值为 16 方向饱和版减去该行方法的平均偏差，负值表示 16 方向版更准。','','|方法|横向 RMS（毫米）|带内占比|急动度（m/s³）|偏差差值与 95% 区间（毫米）|','|---|---:|---:|---:|---:|']
for m in NAMES:
  row=t[(t.model==m)&(t.case=='base')].iloc[0]
  if m=='BA16':diff='参照'
  else:
    c=d[(d['case']=='base')&(d.contrast=='BA16-'+m)&(d.metric=='rmse')].iloc[0]
    diff=f'{c["diff"]:+.3f} [{c.lo:+.3f}, {c.hi:+.3f}]'
  text.append(f'|{NAMES_CN[m]}|{row.rmse:.3f}|{row.cover:.2f}%|{row.jerk500:.2f}|{diff}|')
text+=['','@@CONCLUSION@@']
p=Path('涂胶饱和对照.md')
if '@@EXTRA@@' in p.read_text():p.write_text(p.read_text().replace('@@EXTRA@@','\n'.join(text)))
print('\n'.join(text))
