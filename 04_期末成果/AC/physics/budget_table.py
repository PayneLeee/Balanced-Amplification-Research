import pandas as pd
m=pd.read_csv("means.csv")
model_order=['BA','IIR2_scaled','EMA','FNA','SNA']
m=m[m.study.isin(['J','G'])]
final=m[((m.study=='J') & (m.level==30)) | ((m.study=='G') & (m.level<30))]
assert len(final)==25 and (final.n==10).all()
assert final.feasible.all()
print('|上限|BA|IIR2|EMA|FNA|SNA|实测 jerk 范围|')
print('|---|---:|---:|---:|---:|---:|---:|')
for cap,t in final.groupby('level'):
    values=t.set_index("model").loc[model_order]
    print(f'|{cap:g}|'+'|'.join(f'{v:.2f}' for v in values.rmse)+f'|{t.jerk.min():.2f}–{t.jerk.max():.2f}|')
final.to_csv('budget_feasible.csv',index=False)
