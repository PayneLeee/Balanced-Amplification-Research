from design import models,screen,periods,rates,caps,jobs
from pathlib import Path
from math import comb
import numpy as np,pandas as pd,sys,json
keys=['period','hz','cap']
def bound(v):
    a=np.array(v)
    ids=np.random.default_rng(20261216).integers(0,len(a),size=(20000,len(a)))
    return np.percentile(a[ids].mean(1),[2.5,97.5])
def exact(w,n):return sum(comb(n,j) for j in range(w,n+1))/2**n
def analyze(x,stage,full=True):
    locks=pd.read_csv('reserve_locks.csv' if stage in ['reserve','extra','consistent'] else 'alternative_locks.csv' if stage=='sensitivity' else 'locks.csv')
    d=x[x.study==stage].copy()
    assert not d.duplicated(keys+['model','seed']).any()
    paired=d.merge(locks,on=keys+['model'],suffixes=('','_lock'),validate='many_to_one')
    assert len(paired)==len(d) and np.allclose(paired.kp,paired.kp_lock) and np.allclose(paired.kv,paired.kv_lock)
    groups=d.groupby(keys+['model'])
    table=groups[['rmse','post','jerk','clip','dropout','reject','lock15','intact','actual_period','median_speed','mse_post','mse_else']].mean().reset_index()
    table['legal']=table.jerk<=table.cap
    table=table.merge(locks,on=keys+['model'],validate='one_to_one')
    table.to_csv(stage+'_models.csv',index=False)
    summary=[];contrasts=[];per_seed=[]
    for (p,h,b),t in d.groupby(keys):
        seeds=screen if stage in ['screen','reserve'] else list(range(10)) if stage in ['extra','consistent'] else list(range(30,40))
        if len(t)!=len(seeds)*5:
            assert not full
            continue
        assert set(t.seed)==set(seeds)
        assert t.groupby('seed').phase.nunique().eq(1).all()
        x=t.pivot(index='seed',columns='model',values='rmse')[models]
        avg=x.mean();n=len(x)
        alt=x.drop(columns='BA');best=alt.mean().idxmin()
        difference=alt.sub(x.BA,axis=0)
        joint=difference.min(axis=1)
        wins=int((joint>0).sum())
        reject=t[~t.intact].seed.nunique()
        j=t.groupby('model').jerk.mean()
        ok=bool(j.max()<=b)
        tag=dict(period=p,hz=h,cap=b)
        for seed,row in difference.iterrows():
            per_seed.append(dict(**tag,seed=seed,phase=int(t[t.seed==seed].phase.iloc[0]),joint_gain=row.min(),best=row.idxmin(),**row.to_dict()))
        lows=[]
        for m,v in difference.items():
            l,u=bound(v);lows.append(l)
            contrasts.append(dict(**tag,model=m,n=n,edge=v.mean(),lo=l,hi=u,wins=int((v>0).sum()),median=v.median(),mean_jerk=j[m],ba_jerk=j.BA))
        prob=exact(wins,n)
        passed=(stage in ['confirm','sensitivity','extra','consistent'] and ok and reject==0 and min(lows)>0 and wins>=9 and 2*prob<=.05)
        summary.append(dict(**tag,n=n,legal=ok,fail_seeds=reject,best=best,edge=avg[best]-avg.BA,joint_wins=wins,joint_margin=joint.mean(),sign_p=prob,adjusted_p=min(2*prob,1),max_jerk=j.max(),min_jerk=j.min(),min_lower_bound=min(lows),stable=passed,**avg.to_dict()))
    results=pd.DataFrame(summary)
    if results.empty:return results
    results['eligible']=results.legal & (results.fail_seeds==0)
    results=results.sort_values(['eligible','legal','edge','period','hz','cap'],ascending=[False,False,False,True,False,True])
    results.to_csv(stage+'_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(stage+'_diff.csv',index=False)
    pd.DataFrame(per_seed).to_csv(stage+'_paired.csv',index=False)
    return results
if __name__=='__main__':
    df=pd.read_csv('physical.csv')
    partial='--partial' in sys.argv
    for stage in ['screen','confirm']:
        if stage not in df.study.unique():continue
        a=analyze(df,stage,not partial)
        if a.empty:continue
        print(stage,len(a),a.eligible.sum(),'eligible', (a.edge>0).sum(),'first')
        print(a[keys+['best','edge','joint_wins','fail_seeds','max_jerk','eligible','stable']].round(3).head(10).to_string(index=False))
        if stage=='screen' and '--select' in sys.argv:
            assert not partial and len(a)==27
            top=a.head(2)
            plans=top[keys].merge(pd.read_csv('locks.csv'),on=keys)
            assert len(plans)==10
            plans.to_csv('confirm_locked.csv',index=False)
            jobs(plans, 'confirm',list(range(30,40)))
