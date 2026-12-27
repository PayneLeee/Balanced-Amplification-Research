from summarize import *
v=pd.read_csv('M_raw.csv')
k=pd.read_csv('M_lock.csv').set_index('model')
assert len(v)==48 and v.seed.nunique()==12
for m,t in v.groupby('model'):
    np.testing.assert_allclose(t.kv,k.loc[m,'Kv'])
    np.testing.assert_allclose(t.kp,1.44)
assert set(v.seed).isdisjoint(pd.read_csv('B_raw.csv').seed)
bad=v[v.flag].seed.unique()
print('flagged',bad)
rng=np.random.default_rng(193);out=[]
for label,df in [('all',v),('intact',v[~v.seed.isin(bad)])]:
    a=df.pivot(index='seed',columns='model',values='rmse')
    for m,t in df.groupby('model'):
        diff=a[m]-a.BA
        k,l=np.quantile(rng.choice(diff,(20000,len(diff))).mean(1),[.025,.975])
        out.append(dict(group=label,model=m,n=len(diff),kv=t.kv.mean(),jerk=t.jerk.mean(),within=abs(t.jerk.mean()-21.5)<=.43,rmse=t.rmse.mean(),gap=diff.mean(),lo=k,hi=l,BA_wins=(diff>0).sum()))
r=pd.DataFrame(out);r.to_csv('M_results.csv',index=False)
print(r.round(4).to_string(index=False))
