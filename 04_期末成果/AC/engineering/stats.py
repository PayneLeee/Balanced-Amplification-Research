import pandas as pd,numpy as np
from pathlib import Path
rng=np.random.default_rng(540)
def pair(g,ref='BA'):
    for col in g.columns:
        if col==ref:continue
        z=g[col]-g[ref]
        assert z.notna().all()
        lo,hi=np.quantile(rng.choice(z.to_numpy(),(20000,len(z))).mean(1),[.025,.975])
        yield [col,len(z),z.mean(),lo,hi,int((z>1e-8).sum())]
def vision():
    v=pd.read_csv('test.csv')
    results=[]
    for budget,g in v.groupby('budget'):
        for metric in ['lag','err','wrong','miss']:
            z=g.groupby(['seed','model'])[metric].mean().unstack()
            results.extend([[budget,metric]+s for s in pair(z)])
    p=pd.DataFrame(results,columns='budget metric model n diff lo hi wins'.split())
    p.to_csv('vision_ci.csv',index=False)
    print(p.query("budget<.17 and metric=='lag'").round(4))
    v.groupby(['model','budget','speed','regime'])[['lag','err','wrong','miss']].mean().to_csv('vision_groups.csv')
def physical(task):
    d=pd.read_csv(task+'_raw.csv')
    print(task,'flags',d[d.flag].groupby('profile').seed.unique().to_dict())
    if task=='D':
        t=d.groupby(['controller','model'])[['jerk','rmse','flag']].mean()
        sens=d[~d.seed.isin(d[d.flag].seed)].groupby(['controller','model'])[['jerk','rmse']].mean()
        t.join(sens,rsuffix='_intact').to_csv('dev_cal.csv')
        return
    results=[];stats=[]
    for p,g in d.groupby('profile'):
        for subset,z in [('all',g),('intact',g[~g.seed.isin(g[g.flag].seed)])]:
            if not len(z):continue
            for m,y in z.groupby('model'):
                a=dict(model=m,profile=p,subset=subset,n=len(y),**y[['kp','kv','jerk','rmse','turn','other','flag','clip']].mean().to_dict())
                a['match_ok']=abs(a['jerk']-21.5)<=.43
                stats.append(a)
            for metric in ['rmse','jerk','turn','other']:
                frame=z.pivot(index='seed',columns='model',values=metric)
                if 'BA' in frame:
                    results.extend([[p,subset,metric]+s for s in pair(frame)])
    t=pd.DataFrame(stats)
    t.to_csv(task+'_means.csv',index=False)
    print(t.query("subset=='all'")[['profile','model','kv','jerk','rmse','flag','match_ok']].round(4).to_string(index=False))
    r=pd.DataFrame(results,columns='profile subset metric model n diff lo hi wins'.split())
    r.to_csv(task+'_ci.csv',index=False)
if __name__=='__main__':
    vision()
    for k in ['D','T','M']:
        if Path(k+'_raw.csv').exists():physical(k)
