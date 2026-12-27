from pathlib import Path
import hashlib,json,sys
import pandas as pd,numpy as np
for line in Path("SHA256SUMS").read_text().splitlines():
    ref,key=line.split()
    assert hashlib.sha256(Path(key).read_bytes()).hexdigest()==ref,key
physical=pd.read_csv('physical.csv')
assert physical.key.is_unique
for stage in ['dev','screen','confirm','alt','reserve','extra','consistent']:
    d=physical[physical.study==stage]
    print(stage,len(d),d.intact.sum(),d.seed.nunique())
print("Total steps",physical.frames.sum())
print("Contacts",physical.contact.sum(),"Outside",physical.outside.sum())
print("Median speed range",physical.median_speed.agg(['min','max']).to_numpy())
for name in ['screen','both','reserve','extra','consistent']:
    p=Path(name+'.json')
    if p.exists():
        for batch in json.load(open(p)):
            for spec in batch:
                stored=json.load(open(Path('runs',spec['key'],'result.json')))
                assert stored['spec']==spec
g=physical.groupby(['period','seed'])
print('Largest paired reversal interval spread',g.actual_period.apply(np.ptp).max())
r=pd.read_csv("reserve_summary.csv")
a=pd.read_csv("screen_summary.csv")
t=pd.concat([a[a.legal].assign(source='screen'),r.assign(source='reserve')],ignore_index=True)
assert len(t)==27 and not t.duplicated(['period','hz','cap']).any()
t=t.sort_values(['period','hz','cap'])
t.to_csv('combined.csv',index=False)
print(t[['period','hz','cap','best','edge','joint_wins','source','legal']].round(3).to_string(index=False))
print('First',((t.edge>0)&t.eligible).sum())
print('strict sweep wins',((t.joint_wins==4)&t.eligible).sum())
