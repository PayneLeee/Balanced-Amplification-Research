from paths_c import *
import pandas as pd
d=pd.read_csv('B_raw.csv')
assert set(d.seed).isdisjoint(seeds)
rows=[]
for controller in ['common','BA']:
 for m in ['BA','EMA','FNA','IIR2']:
    r=d[(d.model==m)&(d.controller==controller)]
    assert len(r)==12
    for profile in ['rapid','sparse','variable']:
        for seed in seeds:
            p=planned_share(profile,seed)
            estimate=p*r.turn.mean()+(1-p)*r.other.mean()
            rows.append(dict(controller=controller,model=m,profile=profile,seed=seed,share_plan=p,predict=estimate,constant=r.mse.mean()))
p=pd.DataFrame(rows)
p.to_csv('C_lock.csv',index=False)
r=p.groupby(['controller','profile','model'])[['predict','constant','share_plan']].mean().reset_index()
v=r.pivot(index=['controller','profile'],columns='model',values='predict')
print(v.round(2),v.idxmin(axis=1));print(r.groupby('profile').share_plan.mean())
