import pandas as pd,numpy as np,json
from pathlib import Path
a = pd.read_csv('./by_seed.csv')
assert len(a)==60
ts = pd.read_csv('./turns.csv')
assert ts.groupby(['seed','model']).size().eq(8).all()
assert (a.set_index(['seed','model']).sort_index().delay_ms==ts.groupby(['seed','model']).delay_ms.mean()).all()
T=a.pivot(index='seed',columns='model',values='delay_ms')
J=a.pivot(index='seed',columns='model',values='jerk')
M=['SNA','EMA','BA','IIR2','FNA']
lab=['慢循环','指数平滑','平衡放大 BA','二阶低通','直接前馈']
out={}
for m,l in zip(M,lab):
 out[m]=dict(id=m,name=l,t=T[m].mean(),j=J[m].mean(),xt=J[m].tolist(),yt=T[m].tolist())
rng=np.random.default_rng(20261224)
idx=rng.integers(0,len(T),(50000,len(T)))
def stat(A):
 vals=A.to_numpy()
 return np.round([vals.mean(),*np.quantile(vals[idx].mean(axis=1),[.025,.975])],4).tolist()
for i,j in [('SNA','BA'),('BA','FNA'),('EMA','BA')]:
 print(i,j,'earlier',stat(T[i]-T[j]),'jerk',stat(J[j]-J[i]))
print('less jerk',100*(1-J.BA.mean()/J.FNA.mean()), 'SNA difference', 100*(J.BA.mean()/J.SNA.mean()-1))
print('BA earlier than SNA in every group?',(T.BA<T.SNA).sum(), 'vs FNA', (J.BA<J.FNA).sum())
Path('models.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
