from screening import *
for k in ['weave','drift','adjust']:
 for lag in [0,1,2]:
    t=pd.concat([evaluate(k,s,.2,lag=lag,kps=(.48,),kvs=np.arange(0,2.11,.025)) for s in range(16)])
    w=t.groupby(['model','kv'])[['rmse','jerk','cover']].mean().reset_index()
    w['kind']=k;w['lag']=lag;w.to_csv(f'logs/{k}{lag}.csv',index=False)
    if k=='weave':
        print('pose lag',lag)
        for b in [.8,.9,1,1.1,1.2,1.4]:
            z=w[(w.jerk<=b)&(w.model!='Pos')]
            r=z.loc[z.groupby('model').rmse.idxmin()]
            print(b,' '.join('%s kv%.2f %.2fmm %.1f%%'%(v.model,v.kv,v.rmse,v.cover) for v in r.itertuples()))
