from timing import *
import common7
def compare(seed):
    d=pd.read_csv("results/high_test.csv")
    rows=[]
    for t in [.9,12]:
        u=d[(d.model=='BA')&(d.budget==t)&(d.grid==25)&(d.seed==seed)].iloc[0]
        b,c,p=scenario('weave',seed,.2)
        f=FrozenFilter('BA');f.p=dict(f.p,tau=u.speed)
        full=np.array([f.step(z)@DIR/(4*GAIN) for z in c['U']])[:,0]*c['mm_per_px']*.001
        lin=variant('weave',seed,.2,'BA',u.speed)
        r=control(c['pos'],full,u.gain,KP,24.,lag=1)
        stats=score(r,b)
        rows.append(dict(seed=seed,budget=t,tau=u.speed,max_disp_diff_mm=np.max(np.abs(full-lin))*1e3,rmse_diff=stats['rmse']-u.rmse,cover_diff=stats['cover']-u.cover,jerk500_diff=stats['jerk500']-u.jerk500))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        x=pd.DataFrame([r for cc in pool.map(compare,range(4000,4064)) for r in cc])
    x.to_csv('results/full_vs_4.csv',index=False)
    print(x.abs().groupby('budget').max().to_string())
