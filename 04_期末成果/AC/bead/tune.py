from calibrate import *
# Each method gets 7 response speeds, current to half and double in log steps.
def points(m):return P[m][0]*2.**np.linspace(-1,1,7)
def grid(seed):
    output=[run('weave',seed,.2,'Pos',0.,KP)]
    for m in MODELS[1:]:
        for v in points(m):
            for g in (.75,1.5):
                output.append(run('weave',seed,.2,m,g,KP,tune=v))
    return output
def match(args):
    seed,candidates=args
    return [run('weave',seed,.2,m,g,KP,tune=v) for m,v,g in candidates]
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        d=pd.DataFrame([r for cc in pool.map(grid,DEV) for r in cc])
        d.to_csv('results/tune_grid.csv',index=False)
        candidates=[]
        # Squared jerk is close to quadratic in correction weight over this range.
        for (m,v),q in d.dropna(subset=['tune']).groupby(['model','tune']):
            r=pd.concat([q,d.query('model=="Pos"')])
            def avg(x):return np.mean(np.sqrt(np.maximum(0,coeff[0]*x**2+coeff[1]*x+coeff[2])))-1.
            coeff=np.polyfit([0.,.75,1.5],r.pivot(index='gain',columns='seed',values='jerk').values**2,2)
            if avg(1.5)>=0:candidates.append([m,v,brentq(avg,0,1.5)])
        u=pd.DataFrame([r for cc in pool.map(match,[(s,candidates) for s in DEV]) for r in cc])
    u.to_csv('results/tune_dev.csv',index=False)
    w=u.groupby(['model','tune','gain']).mean(numeric_only=True).reset_index()
    print(w[['model','tune','gain','jerk','rmse','cover']].round(4))
    assert abs(w.jerk-1.).max()<.002
    best=w.loc[w.groupby('model').rmse.idxmin()]
    Path('results/tuned.json').write_text(json.dumps({r.model:[r.gain,KP,r.tune] for r in best.itertuples()},indent=2))
