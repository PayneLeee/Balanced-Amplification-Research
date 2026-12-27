import pandas as pd, numpy as np, json,hashlib
from pathlib import Path
def check():
    for path,check in json.load(open("data/manifest.json")).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==check
def analyze():
    check()
    data=pd.concat([pd.read_csv(f'data/part{i}.csv') for i in range(3)],ignore_index=True)
    assert not data.duplicated(['seed','kind','rule','name']).any()
    assert (data.groupby(['kind','rule','name']).size()==64).all()
    print('N',len(data),'maxforce',data.maxforce.max())
    mean=data.groupby(['kind','rule','name']).mean(numeric_only=True).reset_index()
    mean.to_csv('data/summary.csv',index=False)
    ix=np.random.default_rng(477106).integers(0,64,(20000,64));h=np.stack([np.bincount(x,minlength=64) for x in ix])/64.
    output=[]
    met=['rmse','in2','jerk500','jerk20','p95','in1','in3','in4','in5']
    for (kind,rule),d in data.groupby(['kind','rule']):
        tab={k:a.set_index('seed')[met].sort_index() for k,a in d.groupby('name')}
        for k,z in tab.items():
            if k=='BA16':continue
            dv=(tab['BA16']-z).values
            val=np.einsum('ij,jk->ik',h,dv,optimize=False)
            for j,m in enumerate(met):
                delta=dv[:,j]
                conf=100.-5/3 if kind=='index' and rule=='tuned' and k in ('EMA','IIR2','BA4') and m=='rmse' else 95.
                r=(100.-conf)/2
                lo,hi=np.percentile(val[:,j],[r,100-r])
                output.append(dict(kind=kind,rule=rule,versus=k,metric=m,diff=delta.mean(),lo=lo,hi=hi,conf=conf,nneg=np.sum(delta< -1e-7),npos=np.sum(delta>1e-7),rel=100.*delta.mean()/z[m].mean() if z[m].mean()>1e-10 else np.nan))
    pd.DataFrame(output).to_csv('data/paired.csv',index=False)
    u=mean.query('rule=="tuned"')
    print(u[['name','rmse','p95','in2','jerk500','jerk20','sat','tip_vs_BA16','disp_vs_BA16']].round(4).to_string(index=False))
    ci=pd.DataFrame(output)
    print(ci.query('rule=="tuned" and metric=="rmse"')[['versus','diff','lo','hi','nneg','npos','rel']].round(4).to_string(index=False))
    for m in ['rmse','jerk500']:
        print(mean[mean.name.isin(['BA4','BA16','IIR2','EMA','Open','RingMean','Energy','Clip','VarGate'])].pivot(index=['kind','rule'],columns='name',values=m).round(3).to_string())
    print(mean[mean.name=='BA16'][['kind','rule','sat','in2','rmse','tip_vs_BA512']].round(4))
if __name__=='__main__':analyze()
