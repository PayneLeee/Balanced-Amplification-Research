"""Check sensitivity to measuring smoothness before 20 Hz downsampling, without changing any trajectory metric."""
from timing import *
def freeze():
    data=pd.read_csv('results/timing_dev.csv')
    data=data[data['mode']=='async']
    raw=[]
    for (m,v),u in data.groupby(['model','speed']):
        def poly(k):
            a,b,c=np.polyfit([0.,1.,2.],u.pivot(index='gain',columns='seed',values=k).values**2,2)
            return lambda x:np.mean(np.sqrt(np.maximum(0.,(a*x+b)*x+c)))
        j=poly('jerk500');r=poly('rmse')
        best=minimize_scalar(r,bounds=(0.,2.),method='bounded').x
        for cap in (10.5,11.,11.5,12.,12.5,13.,13.5):
            if j(0)>cap:continue
            g=best if j(best)<=cap else brentq(lambda x:j(x)-cap,0.,best)
            raw.append(dict(model=m,speed=v,budget=cap,gain=g,rmse=r(g),jerk500=j(g)))
    a=pd.DataFrame(raw)
    a.to_csv('results/high_candidates.csv',index=False)
    tuned=a.loc[a.groupby(['model','budget']).rmse.idxmin()]
    tuned.to_csv('results/high_lock.csv',index=False)
    print(tuned.pivot(index='budget',columns='model',values=['speed','rmse','jerk500']).round(3))
if __name__=='__main__':freeze()
