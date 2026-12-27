"""Isolate finite-grid differences for first-order filters. Secondary diagnostic (float only)."""
from a import *
def floatmetrics(split):
    rows,U,truth,axis,sign,ev,mask=load(split)
    out=[];diff=[]
    for al in np.arange(1,100)/100:
        r=(1-al)**(1/SUB)
        # The root closest to 1 of 1-x+x²/2 = r, x = dt/(SUB*tau_eff).
        tm=(DT/SUB)/(1-np.sqrt(2*r-1))
        v=(series(U,'EMA',al,0)@DIR)/(4*GAIN)
        if round(al*100)%5==0:
            for m,p in [('FNA',tm),('SNA',tm/GAIN)]:
                w=(series(U,m,p,0)@DIR)/(4*GAIN)
                err=np.abs(w-v).max()
                assert err<1e-10
                diff.append([split,m,al,p,err])
        ok=np.einsum('ntk,nk->nt',v,axis)*sign>0
        ack=ok[:,1:]&ok[:,:-1]
        check=ack[np.arange(len(U))[:,None,None],ev[:,:,None]+np.arange(9)]
        lag=np.where(check.any(axis=2),1+check.argmax(axis=2),10)*50
        err=np.sqrt((((v-truth)**2).sum(-1)*mask).sum(-1)/mask.sum(1))
        for r,a,b in zip(rows,lag.mean(1),err):out.append([split,*r,al,a,b])
    return out,diff
data=[];err=[]
for sp in ['Dev','Test']:
    r,d=floatmetrics(sp);data.extend(r);err.extend(d)
table=pd.DataFrame(err,columns='split model alpha tau max_abs_px'.split())
print(table.max_abs_px.max());table.to_csv('A_equivalent.csv',index=False)
df=pd.DataFrame(data,columns='split regime seed speed alpha lag err'.split())
avg=df.groupby(['split','alpha'])[['lag','err']].mean().reset_index()
avg.to_csv('A_firstorder.csv',index=False)
for budget in pd.read_csv('A_locks.csv').query("read=='float'").budget.unique():
    al=avg[(avg.split=='Dev')&(avg.err<=budget)].sort_values(['lag','err']).iloc[0].alpha
    print(budget,avg[avg.alpha==al])
