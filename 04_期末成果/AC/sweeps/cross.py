from plant import *
from sweeps import evaluate
import itertools
B=fit()
import sys
wide='--wide' in sys.argv
settings=list(itertools.product([.8,1.1,1.4,1.7] if wide else [.8,1.1,1.4],np.arange(61 if wide else 41)*.15))
prefix='wide_' if wide else ''
budgets=[12,15,20,25,30,40,100]
labels=['rmse','post','jerk','clip']
def pool(split):
 for kind,L,m in itertools.product(range(3),[10,20,40,80],models):
  with np.load(out/'drive'/f'{kind}_{L}_{m}.npz') as data:
   inp=[data[k][[SEEDS.index(s) for s in split]] for k in data]
  yield kind,L,m,inp
def compare(inp,L,grid):
 # One model/interval. Propagate all gain pairs and seeds in parallel.
 n=len(inp[0]);ncase=len(grid)
 g,k=np.repeat(np.array(grid),n,axis=0).T
 # reduce peak memory by broadcasting target, feedback and velocity arrays
 p,e,x,v,u=inp
 origin=30
 count=ncase*n
 y=np.empty((count,721,3));y[:,origin]=np.tile(e[:,origin],(ncase,1))
 h=np.zeros((count,3));delta=np.tile(e[:,origin]-e[:,origin-1],(ncase,1));clip=np.zeros(count)
 for i in range(origin,720):
  cmd=g[:,None]*((x[None,:,i-1,:2]-[100,0])-y[:,i,:2].reshape(ncase,n,2)).reshape(count,2)
  cmd+=(k.reshape(ncase,n,1)*v[None,:,i]).reshape(count,2)
  a=np.empty_like(h);a[:,:2]=cmd;a[:,2]=159.182393777562-y[:,i,2]
  if i>=80:clip+=(np.abs(a)>50).any(1)
  np.clip(a,-50,50,out=a)
  delta=a@B[:3]+h@B[3:6]+delta@B[6:9]+B[9];h=a
  y[:,i+1]=y[:,i]+delta
 values=metrics(y,np.tile(p,(ncase,1,1)),rs=np.arange(80,720,L),warm=80)
 return np.c_[values,clip/640].reshape(ncase,n,-1)
if __name__=='__main__':
 plans=[];dev=[]
 for kind,L,m,a in pool(tune):
  x=compare(a,L,settings).mean(1)
  i=settings.index((1.4,4.2))
  y,_=simulate(B,a,4.2,1.4,warm=30)
  assert np.allclose(metrics(y,a[0],rs=np.arange(80,720,L),warm=80).mean(0),x[i,:3])
  dev.extend([kind,L,m,*pair,*r] for pair,r in zip(settings,x))
  for cap in budgets:
   ok=np.where(x[:,2]<=.95*cap)[0]
   if len(ok):
    best=ok[x[ok,0].argmin()];plans.append([kind,L,m,cap,*settings[best],x[best,2]])
  print('dev',kind,L,m,flush=True)
 pd.DataFrame(dev,columns=['kind','L','model','kp','kv']+labels).to_csv(out/(prefix+'cross_dev.csv'),index=False)
 q=pd.DataFrame(plans,columns=['kind','L','model','budget','kp','kv','devjerk'])
 q.to_csv(out/(prefix+'cross_lock.csv'),index=False)
 rec=[]
 for kind,L,m,a in pool(test):
  w=q[q.kind.eq(kind)&q.L.eq(L)&q.model.eq(m)]
  z=compare(a,L,w[['kp','kv']].values)
  for row,values in zip(w.values,z):rec.extend([*row,seed,*v]for seed,v in zip(test,values))
 d=pd.DataFrame(rec,columns=list(q)+['seed']+labels)
 d.to_csv(out/(prefix+'cross.csv'),index=False)
 avg=d.groupby(list(q))[labels].mean().reset_index();avg['feasible']=avg.jerk<=avg.budget
 avg.to_csv(out/(prefix+'cross_mean.csv'),index=False); print('number over cap',sum(~avg.feasible))
