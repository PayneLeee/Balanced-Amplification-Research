from pathlib import Path
import pandas as pd,numpy as np
from analyze import bound,models
d=pd.read_csv('physical.csv')
s=pd.read_csv('sensitivity_rows.csv')
rows=[];comp=[]
for stage in ['confirm','sensitivity','extra','consistent']:
    t=(s if stage=='sensitivity' else d[d.study==stage])
    for (p,h,b),x in t.groupby(['period','hz','cap']):
        bad=x.loc[~x.intact,'seed'].unique().tolist()
        for subset,df in [('all',x),('intact',x[~x.seed.isin(bad)])]:
            m=df.pivot(index='seed',columns='model',values='rmse')
            avg=m.mean();j=df.groupby('model').jerk.mean()
            best=avg.drop('BA').idxmin()
            u=m.drop(columns='BA').sub(m.BA,axis=0)
            w=u.min(1)>0
            tag=dict(stage=stage,period=p,hz=h,cap=b,subset=subset,n=len(m),failed_seeds=','.join(map(str,bad)),joint=int(w.sum()),best=best,max_jerk=j.max(),legal=(j.max()<=b))
            rows.append(dict(**tag,edge=avg[best]-avg.BA,**avg.to_dict()))
            for model in u:
                v=u[model];lo,hi=bound(v)
                comp.append(dict(**tag,control=model,edge=v.mean(),lo=lo,hi=hi,wins=int((v>0).sum())))
short=pd.DataFrame(rows)
short.to_csv('retest.csv',index=False)
print(short[['stage','period','hz','cap','subset','n','joint','best','edge','max_jerk','failed_seeds']].round(3).to_string(index=False))
pd.DataFrame(comp).to_csv('retest_pairs.csv',index=False)
if Path('combined.csv').exists():
    grid=pd.read_csv('combined.csv').query('eligible==True').copy()
    for m in models[1:]:
        grid['vs_'+m]=grid[m]-grid.BA
    print('Cells beating comparators')
    print(grid.groupby('period')[['vs_'+m for m in models[1:]]].agg(lambda x: int((x>0).sum())))
    print('all', (grid[['vs_'+m for m in models[1:]]]>0).sum().to_dict())
    print(grid.groupby('period').best.value_counts())
