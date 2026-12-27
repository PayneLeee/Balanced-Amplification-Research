from pathlib import Path
import json
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
src=out.parents[1]/'project/平衡放大/experiments/neuromorphic_spiking_servo_v2'
runs=src/'runs'
SEEDS=[*range(10,20),*range(40,50)]
tune=[s for s in SEEDS if s%10<5]
test=[s for s in SEEDS if s not in tune]
models=['BA','IIR2_scaled','EMA','FNA','SNA']
regimes=['Q2_Float64_Clean','Q3_Float64_Shake','Q1a_Spiking_Clean','Q4_Spiking_Shake','Q1b_ADC4bit_Clean']
def fit():
 # Fit the end effector displacement (mm) from present command and previous displacement/command.
 X=[];Y=[]
 for p in sorted(runs.glob('B_*/trajectory.npz')):
  with np.load(p) as a:
   y=a['eef']*1000;u=a['action'][:,:3]*50
  t=np.arange(30,210)
  X.append(np.c_[u[t],u[t-1],y[t]-y[t-1],np.ones(len(t))]);Y.append(y[t+1]-y[t])
 assert len(X)==60
 return np.linalg.lstsq(np.vstack(X),np.vstack(Y),rcond=None)[0]
def batch(paths):
 rows=[]
 for p in paths:
  with np.load(p/'trajectory.npz') as a:
   rows.append([a[k]*1000 for k in ['target','eef','estimated_position','ff']]+[a['action'][:,:3]*50])
 return [np.array(b) for b in zip(*rows)]
def inputs(regime,model,seeds):
 return batch([runs/f'T_{regime}_{model}_s{s}' for s in seeds])
def simulate(B,inp,kv=4.2,kp=1.4,stride=1,offset=0,warm=30,hold_all=False):
 p,e,x,v,u=inp
 n,N=e.shape[:2]
 y=np.empty_like(e);y[:,:warm+1]=e[:,:warm+1]
 h=u[:,warm-1];delta=y[:,warm]-y[:,warm-1]
 clip=np.zeros(n)
 k=np.asarray(kv).reshape(-1,1);g=np.asarray(kp).reshape(-1,1)
 for i in range(warm,N-1):
  j=i-((i-warm-offset)%stride)
  if hold_all or stride==1:
   cmd=g*(x[:,j-1,:2]-[100,0]-y[:,j,:2])+k*v[:,j]
  else:
   cmd=g*(x[:,i-1,:2]-[100,0]-y[:,i,:2])+k*v[:,j]
  a=np.empty_like(h);a[:,:2]=cmd;a[:,2]=159.182393777562-y[:,i,2]
  clip+=(np.abs(a)>50).any(axis=1);np.clip(a,-50,50,out=a)
  delta=a@B[:3]+h@B[3:6]+delta@B[6:9]+B[9];h=a
  y[:,i+1]=y[:,i]+delta
 return y,clip/(N-1-warm)
rev=np.array([35,66,97,128,158,189])
def metrics(y,p,rs=rev,warm=30):
 d=y[:,warm:,:2]-p[:,warm:,:2]+[100,0]
 sq=np.sum(d**2,axis=-1)
 w=rs[:,None]-warm+np.arange(1,11)
 post=np.sqrt(sq[:,w].mean(axis=2)).mean(axis=1)
 full=np.sqrt(sq.mean(axis=1));jerk=np.sqrt((np.diff(y[:,warm:],n=3,axis=1)**2).sum(axis=-1).mean(axis=1))/.125
 return np.stack([full,post,jerk],axis=1)
if __name__=='__main__':
 B=fit();print(B);np.savetxt(out/'plant.csv',B,delimiter=',')
 val=[]
 for r in regimes:
  for m in models:
   inp=inputs(r,m,SEEDS);p,e,x,v,u=inp
   y,clip=simulate(B,inp)
   z=metrics(y,p);true=metrics(e,p)
   for i,s in enumerate(SEEDS):
    val.append([r,m,s,*true[i],*z[i],*list(z[i]-true[i]),np.sqrt(((y[i,30:]-e[i,30:])**2).sum(-1).mean())])
 df=pd.DataFrame(val,columns='regime model seed actual post jerk pred predpost predjerk err posterr jerkerr path'.split())
 print(df.groupby('model')[['err','posterr','jerkerr','path']].mean());print(df.iloc[:,-4:].abs().quantile([.5,.95,1]))
 df.to_csv(out/'validation.csv',index=False)
