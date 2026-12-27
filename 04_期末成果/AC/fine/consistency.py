"""Summarize the 90-comparison family alongside descriptive repeat checks."""
from analyze import *
data=pd.read_csv(BASE/'episodes.csv')
grid=pd.read_csv(BASE/'grid.csv')
tab=pivot(data)
rows=[]
for (t,r),z in tab.groupby(level=['start_ms','radius']):
    g=grid[(grid.radius==r)&(grid.start_ms==t)]
    batches=z.groupby(level='rep').sum()
    assert len(batches)==5 and len(z)==210
    info=dict(start_ms=t,actual_start_ms=t-20,radius=r,BA=int(z.BA.sum()),KF=int(z.KF.sum()),AB=int(z.AB.sum()),both_holm90=bool((g.p_holm90<.05).all() and (g.diff_pp>0).all()),five_leads=bool((batches.BA>batches[['KF','AB']].max(axis=1)).all()))
    for j in range(5):
        for m in ['KF','AB']:info[f'net_{m}_{j}']=int(batches.BA[j]-batches[m][j])
    rows.append(info)
df=pd.DataFrame(rows)
df.to_csv(BASE/'consistency.csv',index=False)
print(df.groupby('start_ms')[['both_holm90','five_leads']].sum())
print(df.query('both_holm90 and five_leads').groupby('actual_start_ms').radius.apply(list))
