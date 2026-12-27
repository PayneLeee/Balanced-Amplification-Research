from analyze import *
df=pd.read_csv('physical.csv')
x=analyze(df,'reserve')
print(x[keys+['edge','legal','joint_wins','best','fail_seeds']].to_string(index=False))
sel=x[x.eligible & (x.edge>0)].head(1)
if '--select' in sys.argv and len(sel):
    sub=sel[keys].merge(pd.read_csv('reserve_locks.csv'),on=keys)
    jobs(sub,'extra',list(range(10)))
if 'extra' in df.study.unique():print(analyze(df,'extra').to_string(index=False))
consistent=x[x.eligible & (x.joint_wins==4)].head(1)
if '--select' in sys.argv and len(sel) and len(consistent) and sel.iloc[0].joint_wins<4:
    sub=consistent[keys].merge(pd.read_csv('reserve_locks.csv'),on=keys)
    jobs(sub,'consistent',list(range(10)))
if 'consistent' in df.study.unique():print(analyze(df,'consistent').to_string(index=False))
