from summarize import *
df=pd.read_csv('B_raw.csv')
mods=['BA','EMA','FNA','IIR2','SNA'];allc=mods+['common']
assert len(df)==408 and df.seed.nunique()==12
z=df[df.controller.isin(allc)]
assert (z.groupby(['seed','controller']).model.nunique()==5).all()
assert (z.groupby('controller')[['kp','kv']].nunique()==1).all().all()
assert (z.groupby(['controller','model']).seed.nunique()==12).all()
a=z.pivot(index=['seed','controller'],columns='model',values='rmse')[mods]
b=a.groupby('controller').mean().loc[allc]
j=z.groupby(['controller','model']).jerk.mean().unstack().loc[allc,mods]
bad=sorted(df[df.flag].seed.unique())
print('flagged',bad);print('rmse',b.round(3));print('jerk',j.round(3))
print(df[df.model=='No-FF'].groupby('controller')[['rmse','jerk','flag']].mean())
b.to_csv('B_rmse.csv');j.to_csv('B_jerk.csv')
diag=np.diag(b.loc[mods])
print('BA wins per column', (a.idxmin(axis=1)=='BA').groupby('controller').sum())
print('Column means',b.loc[mods].mean())
rng=np.random.default_rng(130)
results=[]
def compare(s,name,pair,group):
    d=np.asarray(s);L,H=np.quantile(rng.choice(d,(20000,len(d))).mean(1),[.025,.975])
    results.append(dict(subset=group,test=name,model=pair,n=len(d),value=d.mean(),lo=L,hi=H,positive=(d>0).sum()))
for g,t in [('all',a),('intact',a[~a.index.get_level_values(0).isin(bad)])]:
    for m in mods[1:]:
        gap=(t[m]-t.BA).unstack()
        for c in allc:compare(gap[c],c,m,g)
        compare(gap[mods].mean(1),'equal5',m,g)
        compare(gap['BA']-gap[m],'difference_of_gaps',m,g)
        compare(t[m].unstack()[m]-t.BA.unstack()['BA'],'own',m,g)
    no=df[df.model=='No-FF'].pivot(index='seed',columns='kp',values='rmse')
    for c in allc:
        kp=z[z.controller==c].kp.iloc[0]
        r=t.BA.unstack()[c]
        compare(no.loc[r.index,kp]-r,'noFF_'+c,'No-FF',g)
res=pd.DataFrame(results);res.to_csv('B_contrasts.csv',index=False)
print(res[res.test.isin(['equal5','common','own','difference_of_gaps'])].round(4).to_string(index=False))
old=Path('../factorial/physical.csv')
if old.exists():
    arch=pd.read_csv(old).query('study in ["consistent","extend"]').copy()
    arch.model=arch.model.str.replace('_scaled','')
    match=z[z.model==z.controller].merge(arch,on=['seed','model'],suffixes=('','_old'))
    assert len(match)==60
    print('replicated diagonal',len(match),'max change',abs(match.rmse-match.rmse_old).max())
    np.testing.assert_allclose(match.rmse,match.rmse_old,atol=1e-6)
