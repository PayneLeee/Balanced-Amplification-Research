import pandas as pd
m=pd.read_csv('retest_pairs.csv')
m=m.query('subset=="all" and stage!="sensitivity"')
strs=['|验证|间隔|速度更新|jerk 上限|对 FNA|对 EMA|对 IIR2|对 SNA|同时胜出|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for group in ['confirm','extra','consistent']:
    for cap,t in m[m.stage==group].groupby('cap'):
        r=t.iloc[0]
        label='主复验' if group=='confirm' else '补测复核'
        fmt='|'.join(f'{v:+.3f}' for v in t.set_index('control').loc[['FNA','EMA','IIR2_scaled','SNA']].edge)
        strs.append(f'|{label}|{r.period:g} s|{r.hz} Hz|{cap}|{fmt}|{r.joint}/10|')
print('\n'.join(strs))
