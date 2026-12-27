from filters import *
from a import load,series
import pandas as pd,sys,json
from pathlib import Path
def flow(U,m,p,z):
    if m=='BA':return series(U,m,p,z)@DIR/(4*GAIN)
    f=Filter(m,p,z)
    x=U@DIR/4
    return np.stack([f.step(x[:,t])for t in range(x.shape[1])],1)
def measure(inputs,m,p,z):
    rows,U,truth,axis,sign,ev,mask=inputs
    v=flow(U,m,p,z)
    ok=np.einsum('ntk,nk->nt',v,axis)*sign>0
    ack=ok[:,1:]&ok[:,:-1]
    chk=ack[np.arange(len(U))[:,None,None],ev[:,:,None]+np.arange(9)]
    lag=np.where(chk.any(axis=2),1+chk.argmax(axis=2),10)*50
    err=np.sqrt((((v-truth)**2).sum(-1)*mask).sum(-1)/mask.sum(1))
    wrong=((~ok)&mask).sum(1)/mask.sum(1)
    return pd.DataFrame([(*r,m,p,z,*a)for r,a in zip(rows,zip(lag.mean(1),err,wrong,(~chk.any(2)).mean(1)))],columns='regime seed speed model p z lag err wrong miss'.split())
def main():
    init=load('Dev');names=['AB','KF','Euro','Linear','BA','EMA','IIR2']
    records=[]
    for m in names:
        for p,z in configs(m):
            d=measure(init,m,p,z)
            records.append(dict(model=m,p=p,z=z,**d[['lag','err','wrong','miss']].mean().to_dict()))
        print(m,flush=True)
    df=pd.DataFrame(records);df.to_csv('devscan.csv',index=False)
    lock=[]
    for budget in [.16601578427628577,.18973232488718372]:
        for m,g in df.groupby('model'):
            feasible=g[g.err<=budget]
            t=feasible.sort_values(['lag','err','wrong']) if len(feasible) else g.sort_values('err')
            lock.append(dict(**t.iloc[0].to_dict(),budget=budget,within_dev=bool(len(feasible))))
    out=pd.DataFrame(lock)
    out.to_csv('locks.csv',index=False)
    print(out.round(4).to_string(index=False),flush=True)
    test=load('Test');result=[]
    for r in out.itertuples():
        result.append(measure(test,r.model,r.p,r.z).assign(budget=r.budget))
    raw=pd.concat(result);raw.to_csv('test.csv',index=False)
    res=raw.groupby(['budget','model'])[['lag','err','wrong','miss']].mean().reset_index()
    res['ok']=res.err<=res.budget;res.to_csv('summary.csv',index=False);print(res.round(5))
if __name__=='__main__':main()
