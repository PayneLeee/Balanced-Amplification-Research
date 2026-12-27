from summarize import *
d=pd.read_csv('C_raw.csv')
lock=pd.read_csv('C_lock.csv')
keys=['profile','controller','model','seed']
assert len(d)==len(lock)==288 and not d.duplicated(keys).any()
r=d.merge(lock,on=keys,validate='1:1')
assert len(r)==288
assert (r.groupby(['controller','profile'])[['kp','kv']].nunique()==1).all().all()
assert set(d.seed).isdisjoint(pd.read_csv('B_raw.csv').seed)
u=r.groupby(['controller','profile','model'])[['share_plan','share','predict','constant','mse','rmse','jerk','flag','reversals']].mean()
print(u.round(3).to_string());u.to_csv('C_means.csv')
print('Flags',r[r.flag].groupby('profile').seed.unique())
rows=[]; winners=[]
rng=np.random.default_rng(105)
for (c,p),z in r.groupby(['controller','profile']):
    flagged=set(z.loc[z.flag,'seed'])
    for label,df in [('all',z),('intact',z[~z.seed.isin(flagged)])]:
        if df.empty:continue
        w=df.pivot(index='seed',columns='model',values=['mse','predict','constant','rmse'])
        winners.append([c,p,label]+[w[n].mean().idxmin()for n in ['predict','constant','mse','rmse']])
        for m in ['EMA','FNA','IIR2']:
            gap={n:w[n][m]-w[n].BA for n in ['predict','constant','mse','rmse']}
            pred,flat,actual,rmse=[v.mean()for v in gap.values()]
            l,h=np.quantile(rng.choice(gap['mse'],(20000,len(df.seed.unique()))).mean(1),[.025,.975])
            rows.append(dict(controller=c,profile=p,subset=label,n=len(w),model=m,pred=pred,flat=flat,actual=actual,lo=l,hi=h,delta_rmse=rmse,hit=pred*actual>0,basehit=flat*actual>0,abs_error=abs(pred-actual),base_error=abs(flat-actual)))
out=pd.DataFrame(rows);out.to_csv('C_test.csv',index=False)
print(out[out.subset=='all'].round(3).to_string(index=False))
print(out.groupby('subset')[['hit','basehit','abs_error','base_error']].mean())
w=pd.DataFrame(winners,columns='controller profile subset pred flat actual rmse'.split())
w.to_csv('C_winners.csv',index=False);print(w)
