from mechanism.glue_fit import *
if __name__=='__main__':
    locked=pd.read_csv(out/'glue_params.csv')
    with ProcessPoolExecutor(5) as pool:
        df=pd.DataFrame([r for block in pool.map(test,[(k,s,locked[locked.kind==k].to_dict('records')) for k in scenes for s in range(16)]) for r in block])
    assert len(df)==256
    df.to_csv(out/'glue_devcheck.csv',index=False)
    chk=df.groupby(['kind','name'])[['rmse','jerk500','dev_e','dev_j']].mean()
    print(chk.round(6).to_string(),flush=True)
    print((chk.rmse-chk.dev_e).abs().max(),(chk.jerk500-chk.dev_j).abs().max())
