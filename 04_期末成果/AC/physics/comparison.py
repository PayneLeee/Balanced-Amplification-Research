import pandas as pd,numpy as np
from pathlib import Path
p=Path('../sweeps')
def compare():
    off=[]
    for s,f in zip('CFJX',['cadence_mean.csv','frequency_mean.csv','fine_budget_mean.csv','sensitivity.csv']):
        t=pd.read_csv(p/f)
        if s=='C':t=t.query('type=="FF"').assign(level=t.hz)
        if s=='F':t=t.query('variant=="primary"').assign(level=t.interval)
        if s=='J':t=t.query('objective=="rmse"').assign(level=t.budget)
        if s=='X':t=t.query('kind==1 and variant=="primary" and margin==0.05').assign(level=20,regime='Q3')
        t=t.assign(study=s,q=t.regime.str[:2])
        off.append(t[t.q.isin(["Q2","Q3","Q4"])][['study','q','level','model','rmse','post','jerk']])
    df=pd.read_csv('means.csv',dtype={'level':float})
    joined=df.merge(pd.concat(off),on=['study','q','level','model'],how='left',suffixes=['','_offline'],validate='one_to_one')
    joined['delta']=joined.rmse-joined.rmse_offline
    joined.to_csv('physics_vs_offline.csv',index=False)
if __name__=='__main__':compare()
