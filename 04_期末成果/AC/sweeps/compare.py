from plant import *
rng=np.random.default_rng(204)
comparisons=[]
def stats(f,tag,fields,guard=False):
 d=pd.read_csv(f)
 for params,w in d.groupby(fields):
  for k in ['rmse','post','jerk']:
   a=w.pivot_table(index='seed',columns='model',values=k)
   if 'BA' not in a:continue
   for c in a.columns:
    if c=='BA':continue
    z=(a[c]-a.BA).dropna()
    ref=w[w.model==c];ba=w[w.model=='BA']
    ok=True
    if guard:ok=max(ba.jerk.mean(),ref.jerk.mean())<=ba.budget.iloc[0]+1e-9
    lo,hi=np.quantile(rng.choice(z,(5000,len(z))).mean(1),[.025,.975])
    comparisons.append(dict(experiment=tag,**dict(zip(fields,params)),metric=k,reference=c,n=len(z),BA=a.BA.mean(),ref=a[c].mean(),advantage=z.mean(),lo=lo,hi=hi,within_budget=ok))
stats(out/'cadence.csv','updates',['regime','type','hz'])
stats(out/'frequency.csv','frequency',['regime','variant','interval'])
for prefix in ['','guard_','wide_','fine_']:
 stats(out/(prefix+'budget.csv'),prefix+'budget',['regime','objective','budget'],True)
for prefix in ['','wide_']:
 stats(out/(prefix+'cross.csv'),prefix+'cross',['kind','L','budget'],True)
df=pd.DataFrame(comparisons);df.to_csv(out/'paired.csv',index=False)
print(df.query("experiment=='wide_budget' and regime=='Q3_Float64_Shake' and objective=='rmse' and metric=='rmse' and budget==20")[['reference','advantage','lo','hi']].round(3))
