"""Secondary fixed-cell check. Remove only initial-lock failures during development; evaluation is unchanged."""
from design import *
def alternate():
    phys=pd.read_csv('physical.csv')
    dev=phys[phys.study=='dev']
    invalid=dev[dev.first_error>30].seed.unique().tolist()
    assert invalid==[10]
    assert len(dev)==24
    rows=[]
    # Leave original cadence phases unchanged for the remaining seven states.
    for p in periods:
        a=drive(p)
        for mi,m in enumerate(models):
            for hz in rates:
                grid,err,jerk=evaluate(a,mi,hz)
                avg=err[:,1:].mean(axis=1);j=jerk[:,1:].mean(axis=1)
                for cap in caps:
                    eligible=np.where(j<=cap*.90)[0]
                    k=eligible[avg[eligible].argmin()]
                    rows.append([p,hz,cap,m,*grid[k],avg[k],j[k]])
    df=pd.DataFrame(rows,columns='period hz cap model kp kv dev_rmse dev_jerk'.split())
    df.to_csv('alternative_locks.csv',index=False)
if __name__=='__main__':alternate()
