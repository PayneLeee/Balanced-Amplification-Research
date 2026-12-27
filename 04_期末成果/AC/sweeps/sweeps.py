from plant import *
import itertools
B=fit()
keys=['rmse','post','jerk','clip']
def evaluate(a,**kw):
 y,c=simulate(B,a,**kw)
 return np.c_[metrics(y,a[0]),c]
def report(rate,tag):
 x=pd.DataFrame(rate,columns=['regime','model','seed','type','hz','phase']+keys)
 x.to_csv(out/(tag+'.csv'),index=False)
 y=x.groupby(['regime','type','hz','model','seed'])[keys].mean().reset_index()
 z=y.groupby(['regime','type','hz','model'])[keys].mean()
 z.to_csv(out/(tag+'_mean.csv'))
 print(z.loc[('Q2_Float64_Clean','FF')].round(2))
def cadence():
 rows=[]
 for r,m in itertools.product(regimes,models):
  a=inputs(r,m,SEEDS)
  for stride in [1,2,4,10]:
   for full in [False,True]:
    for phase in range(stride):
     z=evaluate(a,stride=stride,offset=phase,hold_all=full)
     rows.extend([r,m,s,'XY' if full else 'FF',20//stride,phase,*v] for s,v in zip(SEEDS,z))
 report(rows,'cadence')
def grid(margin=0,wide=False):
 prefix="guard_" if margin else ""
 gridlist=list(itertools.product([.8,1.1,1.4],np.arange(41)*.15))
 if wide:
  gridlist=list(itertools.product([.8,1.1,1.4,1.7],np.arange(61)*.15))
  prefix='wide_'
 def calc(a,comb):
  n=len(a[0])
  kp,kv=np.repeat(np.array(comb),n,axis=0).T
  z=evaluate([np.tile(x,(len(comb),1,1))for x in a],kp=kp,kv=kv)
  return z.reshape(len(comb),n,-1)
 vlist=[]
 for r,m in itertools.product(regimes,models):
  a=inputs(r,m,tune)
  z=calc(a,gridlist)
  vlist.extend([r,m,k,v,*row] for (k,v),row in zip(gridlist,z.mean(1)))
 dev=pd.DataFrame(vlist,columns=['regime','model','kp','kv']+keys)
 dev.to_csv(out/(prefix+'dev_grid.csv'),index=False)
 lock=[]
 for (r,m),w in dev.groupby(['regime','model']):
  for objective in ['rmse','post']:
   for budget in [12,15,20,25,30,40,100]:
    feasible=w[w.jerk<=budget*(1-margin)]
    if not feasible.empty:
     q=feasible.sort_values([objective,'jerk']).iloc[0]
     lock.append([r,m,objective,budget,q.kp,q.kv,q.jerk])
 plan=pd.DataFrame(lock,columns=['regime','model','objective','budget','kp','kv','dev_jerk'])
 plan.to_csv(out/(prefix+"locked.csv"),index=False)
 results=[]
 for (r,m),w in plan.groupby(['regime','model']):
  a=inputs(r,m,test)
  z=calc(a,w[['kp','kv']].to_numpy())
  for param,e in zip(w.values,z):
   results.extend([*param,s,*row] for s,row in zip(test,e))
 df=pd.DataFrame(results,columns=list(plan)+['seed']+keys)
 df.to_csv(out/(prefix+"budget.csv"),index=False)
 b=df.groupby(list(plan))[keys].mean().reset_index()
 b['feasible']=b.jerk<=b.budget
 b.to_csv(out/(prefix+"budget_mean.csv"),index=False)
 print(b[(b.regime==regimes[1])&(b.objective=='rmse')].pivot(index='budget',columns='model',values='rmse').round(2))
if __name__=='__main__':
 cadence();grid();grid(.05);grid(.05,True)
