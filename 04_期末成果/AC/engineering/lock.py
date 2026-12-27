import pandas as pd,json
x=pd.read_csv('locks.csv').query('budget<0.17')
d=pd.read_csv('pos_dev.csv')
x=pd.concat([x,d.loc[d.groupby('model').rmse.idxmin()]])
params={r.model:[r.p,r.z]for r in x.itertuples()}
params.update(BA60=[.06,0],Lin60=[.06,0])
print(params)
json.dump(params,open('params.json','w'),indent=2)
