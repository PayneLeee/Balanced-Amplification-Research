from a import *
def dense(split,dev=None):
    rows,U,truth,axis,sign,ev,mask=load(split)
    scan=[]
    configs={'BA':[(t/1000,0) for t in range(10,207,2)],'IIR2':[(p/2,z)for z in [.85,.6,1.1,1.4]for p in range(6,105)]}
    for m in configs:
        for p,z in configs[m]:
            if dev is not None and (m,p,z) not in dev:continue
            v=(series(U,m,p,z)@DIR)/(4*GAIN)
            ok=np.einsum('ntk,nk->nt',v,axis)*sign>0
            ack=ok[:,1:]&ok[:,:-1]
            check=ack[np.arange(len(U))[:,None,None],ev[:,:,None]+np.arange(9)]
            lag=np.where(check.any(axis=2),1+check.argmax(axis=2),10)*50
            err=np.sqrt((((v-truth)**2).sum(-1)*mask).sum(-1)/mask.sum(1))
            scan.append([m,p,z,lag.mean(),err.mean()])
    return pd.DataFrame(scan,columns='model param damping lag err'.split())
d=dense('Dev')
d.to_csv('A_dense_dev.csv',index=False)
locks=[]
for b in pd.read_csv('A_locks.csv').query("read=='float'").budget.unique():
    for m in ['IIR2','IIR2+','BA']:
        t=d[(d.model==m.rstrip('+'))&(d.err<=b)]
        if m=='IIR2':t=t[t.damping==.85]
        row=t.sort_values(['lag','err']).iloc[0].to_dict()
        locks.append(dict(**row,budget=b,choice=m))
locks=pd.DataFrame(locks)
res=dense('Test',set(zip(locks.model,locks.param,locks.damping))).merge(locks,on=['model','param','damping'],suffixes=('','_dev'))
print(res);res.to_csv('A_dense.csv',index=False)
