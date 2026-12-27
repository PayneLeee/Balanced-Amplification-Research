from analyze import *
d=pd.read_csv('physical.csv')
df=d.merge(pd.read_csv('reuse.csv'),on='key',validate='one_to_many')
assert len(df)==100 and df.alt_key.is_unique
df['study']='sensitivity';df['cap']=df.alt_cap
df.to_csv('sensitivity_rows.csv',index=False)
print(analyze(df,'sensitivity').to_string(index=False))
