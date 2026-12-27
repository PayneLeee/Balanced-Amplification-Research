import pandas as pd
x=pd.read_csv('physical.csv')
d=x[x.study.isin(['consistent','extend'])]
rows=[]
for name,t in [('combined',d),('new',d[d.study=='extend']),('intact',d[~d.seed.isin(d[~d.intact].seed)])]:
    y=t.groupby('model')[['mse_post','mse_else','rmse','post','share','jerk']].mean()
    for model in ['IIR2_scaled','FNA','SNA','EMA']:
        g=y.loc[model]-y.loc['BA']
        rows.append(dict(sample=name,model=model,post_component=g.mse_post,other_component=g.mse_else,rmse_edge=g.rmse,post_edge=g.post))
out=pd.DataFrame(rows);out.to_csv('decomposition.csv',index=False)
print(out.round(4))
