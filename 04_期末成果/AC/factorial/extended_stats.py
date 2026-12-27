import pandas as pd,numpy as np
from analyze import bound,exact
from pathlib import Path
import json
data=pd.read_csv('physical.csv')
plan=[s for b in json.load(open('extend.json')) for s in b]
extra=data[data.study=='extend']
assert len(plan)==len(extra)==90
for spec in plan:
    item=json.load(open(Path('runs',spec['key'],'result.json')))
    assert item['spec']==spec
assert not set(extra.seed)&set(data[data.study!='extend'].seed)
main=data[data.study=='consistent']
for v in ['period','hz','cap','kp','kv']:
    assert pd.concat([main,extra]).groupby('model')[v].apply(np.ptp).le(1e-12).all()
rows=[]
for sample,t in [('original',main),('new',extra),('combined',pd.concat([main,extra]))]:
    bad=t.loc[~t.intact,'seed'].unique().tolist()
    for subset,df in [('all',t),('intact',t[~t.seed.isin(bad)])]:
        a=df.pivot(index='seed',columns='model',values='rmse')
        joint=(a.drop(columns='BA').min(1)>a.BA).sum()
        for model in a.drop(columns='BA'):
            v=a[model]-a.BA
            lo,hi=bound(v);r=df[df.model==model];b=df[df.model=='BA']
            rows.append(dict(sample=sample,subset=subset,model=model,n=len(a),joint=joint,sign_p=exact(joint,len(a)),wins=(v>0).sum(),ba=a.BA.mean(),rmse=a[model].mean(),gap=v.mean(),lo=lo,hi=hi,ba_jerk=b.jerk.mean(),jerk=r.jerk.mean(),ba_post=b.post.mean(),post=r.post.mean(),bad=','.join(map(str,bad))))
        if subset=='all':
            print(sample,'flags',bad,'joint wins',joint,'/',len(a))
            print(df.groupby('model')[['rmse','jerk','post','clip']].mean().round(4))
out=pd.DataFrame(rows)
out.to_csv('extended.csv',index=False)
print(out.query('model=="EMA"')[['sample','subset','gap','lo','hi','wins','sign_p']].round(5))
