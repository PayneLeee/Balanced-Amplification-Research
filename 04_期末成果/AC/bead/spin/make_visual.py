import json
import pandas as pd
import numpy as np
from pathlib import Path
folder=Path(__file__).parent
def listf(x):
 return np.round(x.astype(float),6).tolist()
def norm(x):return np.linalg.norm(x,axis=-1)
def stats(df,name):
 return {n:listf(sub[['rmse','jerk500','in2' if name=='name' else 'cover']].mean().values) for n,sub in df.groupby(name)}
g=pd.read_csv(folder.parent/'sat_glue/results/test.csv')
df=pd.read_csv(folder/'data/part0.csv')
obj={'pop':stats(df,'name'),'demo':stats(df[df.seed==8636],'name')}
for n in ['EMA','BA16','IIR2','BA4','Open','sameE']:
 a=np.load(folder/f'raw/8636_{n}.npz')
 z=(a['tip']-a['center'])[500:]*1000
 err=norm(z)
 assert abs(np.mean(err[:-1]**2)**.5-obj['demo'][n][0])<1e-5
 obj[n]=dict(error=listf(err),xy=listf(z),sat=listf(a['counts'][20:,1]/1280),disp=listf(a['disp'][20:]*1e3))
 j=norm(np.diff(a['tip'][500:],axis=0,n=3)/.002**3)
 obj[n]['jr']=listf(np.sqrt(np.mean(np.pad(j,(0,2)).reshape(120,25)**2,axis=1)))
 print(n,err.max(),obj['demo'][n])
obj['ang']=listf(a['angle'][500:]);obj['rot']=listf((np.abs(np.gradient(a['angle'][500:]))>.000001))
obs=a['obs']*1e3
obj['flow']=listf(np.diff(obs,axis=0)[19:])
obj['goal']=listf(np.diff(a['center'][::25],axis=0)[19:]*1e3)
for k in ['normal','gain4','local']:
 x=g[(g['case']==k)&(g['mode']=='fixed')]
 obj[k]={'pop':stats(x,'model'),'demo':stats(x[x.seed==7118],'model')}
 for n in ['BA4','BA16']:
    a=np.load(folder.parent/f'sat_glue/examples/{k}_fixed_7118/{n}.npz')
    z=(a['tip'][:,1]-a['board_y'])[500:]*1000
    obj[k][n]=dict(error=listf(z),sat=listf(a['diag16'][20:,1]/1280),fault=listf(a['flow_fault_counts'][20:]))
    print(k,n,z.min(),z.max(),obj[k]['demo'][n],obj[k]['pop'][n])
(folder/'frames.json').write_text(json.dumps(obj,allow_nan=False))
ids=['EMA','BA4','IIR2','VarEMA']
mat=df.pivot(index='seed',columns='name',values='rmse')
mat['VarEMA']=pd.read_csv(folder/'data/extra_test.csv').query('model=="VarEMA"').set_index('seed').rmse
ac=pd.read_csv(folder/'data/paired.csv').query("rule=='tuned' and metric=='rmse'").set_index('versus')
ex=pd.read_csv(folder/'data/extra_paired.csv').query("model=='VarEMA' and reference=='BA16' and metric=='rmse'").iloc[0]
fig=[dict(name=k,diff=listf((mat[k]-mat.BA16).values),lo=-ac.loc[k,'hi'] if k!='VarEMA' else ex.lo95,hi=-ac.loc[k,'lo'] if k!='VarEMA' else ex.hi95) for k in ids]
(folder/'fig.json').write_text(json.dumps(fig))
