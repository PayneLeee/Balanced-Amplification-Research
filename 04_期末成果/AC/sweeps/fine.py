from plant import *
from sweeps import evaluate
import itertools
grid=list(itertools.product(np.round(np.arange(.5,1.71,.1),2),np.arange(61)*.15))
def calc(a,comb):
 n=len(a[0])
 kp,kv=np.repeat(np.array(comb),n,axis=0).T
 z=evaluate([np.tile(x,(len(comb),1,1))for x in a],kp=kp,kv=kv)
 return z.reshape(len(comb),n,-1)
plan=[]
for r in regimes:
 for m in models:
  a=inputs(r,m,tune)
  values=np.concatenate([calc(a,grid[i:i+60]).mean(1)for i in range(0,len(grid),60)])
  for budget in [12,15,20,25,30,40,100]:
   for objective,col in [('rmse',0),('post',1)]:
    ids=np.where(values[:,2]<=.95*budget)[0]
    if len(ids):
     best=ids[values[ids,col].argmin()];plan.append([r,m,budget,objective,*grid[best],values[best,2]])
cols='regime model budget objective kp kv dev_jerk'.split()
lock=pd.DataFrame(plan,columns=cols);lock.to_csv(out/'fine_locked.csv',index=False)
rec=[]
for (r,m),w in lock.groupby(['regime','model']):
 a=inputs(r,m,test)
 for param,z in zip(w.values,calc(a,w[['kp','kv']].values)):
  rec.extend([*param,s,*v] for s,v in zip(test,z))
d=pd.DataFrame(rec,columns=cols+' seed rmse post jerk clip'.split());d.to_csv(out/'fine_budget.csv',index=False)
avg=d.groupby(cols)[['rmse','post','jerk','clip']].mean().reset_index()
avg['feasible']=avg.jerk<=avg.budget
avg.to_csv(out/'fine_budget_mean.csv',index=False)
print(avg[~avg.feasible].shape)
