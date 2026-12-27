from bench import *
import pandas as pd
def evaluate(k,seed,jit,rate=24,lag=0,kps=(.18,.32,.48,.7),kvs=np.arange(0,1.65,.05)):
    board,cam,pred=scenario(k,seed,jit)
    cfg=[(m,g,p) for m in MODELS for p in kps for g in (kvs if m!='Pos' else [0])]
    kp=np.array([p for m,g,p in cfg])
    inc=np.stack([g*pred[m] for m,g,p in cfg])
    u=(1-DT*rate);a=u**SUB;h=DT*u*(1-a)/(1-u)
    y=np.zeros_like(kp);v=y.copy()
    hist=[y];cmd=[]
    for j in range(140):
        ref=(kp*(cam['pos'][max(0,j-lag)]-y)+inc[:,j])/F
        cmd.append(ref)
        y=y+h*v+(F-h)*ref
        v=a*v+(1-a)*ref
        hist.append(y)
    hist=np.array(hist)
    diff=(hist[20:]-board[500::SUB,None])*1000
    df=pd.DataFrame(cfg,columns=['model','kv','kp'])
    df['kind']=k;df['sensor']=jit;df['seed']=seed
    df['jerk']=np.sqrt((np.diff(hist[20:],axis=0,n=3)**2).mean(0))/F**3
    df['rmse']=np.sqrt((diff**2).mean(0))
    df['cover']=(abs(diff)<=1.5).mean(0)*100
    return df
if __name__=='__main__':
 d=pd.concat([evaluate(k,s,j) for s in range(8) for k in ['drift','weave','adjust'] for j in [.2,.45]])
 m=d.groupby(['kind','sensor','model','kp','kv'])[['rmse','jerk','cover']].mean().reset_index()
 m.to_csv('logs/screen.csv',index=False)
 for k in ['drift','weave','adjust']:
  for j in [.2,.45]:
   z=m.query('kind==@k and sensor==@j and kp==.32')
   print(k,j)
   print(z.query('kv==1 or model=="Pos"').set_index('model')[['rmse','jerk','cover']].round(2).T.to_string())
   for budget in ([.6,.8,1.,1.3] if j==.2 else [1.1,1.5,2.,2.5]):
    q=z[z.jerk<=budget]
    a=q.loc[q.groupby('model').rmse.idxmin()]
    print(budget,' '.join('%s %.2f %.2f %.1f'%(r.model,r.kv,r.rmse,r.cover) for r in a.itertuples()))
