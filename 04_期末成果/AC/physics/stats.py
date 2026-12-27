from pathlib import Path
import numpy as np,pandas as pd
def ci(a):
    """Two-sided pointwise percentile intervals. One unit = one paired initial state."""
    a=np.array(a)
    samples=np.random.default_rng(20261216).integers(len(a),size=(20000,len(a)))
    l,h=np.percentile(a[samples].mean(1),[2.5,97.5])
    return dict(n=len(a),mean=a.mean(),lo=l,hi=h,wins=(a>0).sum(),median=np.median(a))
def tables(df):
    assert df.key.is_unique
    # Same gain pair serves more than one cap. Reuse only identical trials, not independent replicates.
    locked=pd.read_csv('fine_locked.csv')
    copies=[]
    for st,factor in [('J',1.),('G',.9)]:
      for r in locked.query('regime=="Q3_Float64_Shake" and objective=="rmse" and budget<=30').itertuples():
        tmp=df[(df.study==st)&(df.model==r.model)&np.isclose(df.kp,r.kp*factor)&np.isclose(df.kv,r.kv*factor)]
        if st=='G' and not ((df.study=='G')&(df.level==r.budget)&(df.model=='BA')).any():continue
        if len(tmp): copies.append(tmp.assign(level=r.budget))
    df=pd.concat([df[~df.study.isin(['J','G'])]]+copies,ignore_index=True)
    cols=['study','q','level','model']
    assert not df.duplicated(cols+['seed']).any()
    vals=['rmse','post','jerk','clip','lock15','reject','dropout','rgb95','events','share','mse_post','mse_else','actual_period','median_speed','rmse_30','post_30','jerk_30']
    g=df.groupby(cols)
    m=g[vals].mean()
    m['n']=g.size();m['intact']=g.intact.sum()
    m=m.reset_index()
    m['feasible']=~m.study.isin(['J','G','X','Y'])|(m.jerk<=m.level)
    m.to_csv('means.csv',index=False)
    records=[];diffs={}
    for (study,q,level),sub in df.groupby(cols[:3]):
        ba=sub[sub.model=='BA'].set_index('seed')
        for model,x in sub.groupby('model'):
            if model=='BA':continue
            common=ba.index.intersection(x.seed)
            if not len(common):continue
            a=ba.loc[common];b=x.set_index('seed').loc[common]
            ok=a.intact & b.intact
            feasible=study not in 'JGXY' or max(a.jerk.mean(),b.jerk.mean())<=level
            for field in ['rmse','post','jerk','mse_post','mse_else']:
                d=b[field]-a[field]
                diffs[(study,q,level,model,field)]=d
                for subset,v in [('all',d),('intact',d[ok])]:
                    if not len(v):continue
                    records.append(dict(study=study,q=q,level=level,control=model,field=field,subset=subset,**ci(v),both_feasible=feasible if subset=='all' else (study not in 'JGXY' or max(a[ok].jerk.mean(),b[ok].jerk.mean())<=level)))
    p=pd.DataFrame(records)
    p.to_csv('contrasts.csv',index=False)
    tests=[]
    for study,q,m,l1,l2 in [('C','Q4','IIR2_scaled',20,2),('C','Q2','IIR2_scaled',20,2),('F','Q2','IIR2_scaled',.5,2),('F','Q2','IIR2_scaled',.5,3),('G/J','Q3','FNA',20,30)]:
        def get(l):return diffs.get(((study.split('/')[0] if l==l1 else study.split('/')[-1]),q,l,m,'rmse'),pd.Series(dtype=float))
        d=(get(l1)-get(l2)).dropna()
        if len(d): tests.append(dict(study=study,q=q,control=m,first=l1,second=l2,**ci(d)))
    pd.DataFrame(tests).to_csv('interactions.csv',index=False)
    return m,p
if __name__=='__main__':
    x=pd.read_csv('metrics.csv')
    m,p=tables(x)
    print(x.groupby('study').intact.agg(['sum','size']))
    print(p.query('subset=="all" and field=="rmse"')[['study','q','level','control','n','mean','lo','hi','wins','both_feasible']].round(3).to_string(index=False))
