from pathlib import Path
import numpy as np,pandas as pd,json
obs=json.loads(Path('models.json').read_text())
M=['SNA','EMA','IIR2','FNA']
g=pd.read_csv('../AC/ba_priority/test.csv')
p=g.query('phase=="main"')
t=(100-p.pivot(index='seed',columns='model',values='cover'))*1.8
j=p.pivot(index='seed',columns='model',values='jerk')
assert t.shape==(64,5) and t.isna().sum().sum()==0
assert j.mean().max()/j.mean().min()<1.003
diff=t.sub(t.BA,axis=0)[M].round(4)
assert (diff.min(axis=1)>0).sum()==52 and (diff.min(axis=1)==0).sum()==11 and (diff.min(axis=1)<0).sum()==1
out={}
for m in M:
 a=obs[m];ba=obs['BA']
 gap=np.array(ba['yt'])-np.array(a['yt']);smooth=(1-np.array(a['xt'])/np.array(ba['xt']))*100
 assert not np.any((gap>0)&(smooth>0))
 v=diff[m].values
 print(m,'faster+smoother',((gap>0)&(smooth>0)).sum(), 'ties faster',((gap==0)&(smooth>0)).sum())
 out[m]=dict(x=gap.tolist(),y=smooth.tolist(),mx=ba['t']-a['t'],my=(1-a['j']/ba['j'])*100,beads=v.tolist(),avg=v.mean())
Path('pair.json').write_text(json.dumps(out))
diff.to_csv('bead_diff.csv')
