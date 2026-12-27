import pandas as pd
df=pd.read_csv('metrics.csv')
rows=[]
for study,q in [('F','Q2'),('C','Q4'),('C','Q2'),('X','Q3'),('J','Q3'),('G','Q3')]:
    for level,t in df[(df.study==study)&(df.q==q)].groupby('level'):
        for control in ['IIR2_scaled','FNA']:
            a=t[t.model=='BA'].set_index('seed')
            b=t[t.model==control].set_index('seed')
            common=a.index.intersection(b.index)
            if not len(common):continue
            a=a.loc[common];b=b.loc[common]
            u=(b.mse_post-a.mse_post).mean();v=(b.mse_else-a.mse_else).mean()
            assert abs((b.rmse**2-a.rmse**2).mean()-u-v)<1e-7
            rows.append(dict(study=study,q=q,level=level,control=control,n=len(a),share=a.share.mean(),share_diff=(b.share-a.share).abs().max(),during=u,other=v,total=u+v,rmse_diff=(b.rmse-a.rmse).mean()))
out=pd.DataFrame(rows)
out.to_csv('components.csv',index=False)
print(out.query('study in ["F","C","X"] and (control=="IIR2_scaled" or study=="X")').round(3).to_string(index=False))
