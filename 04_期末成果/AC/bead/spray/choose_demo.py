from study import *
def demo(k,r,pl,az,tag):
    df=pd.read_csv('results/trials_%s_%d_%s.csv'%(k,r,pl))
    d=df[(df.az==az)&(df.rule.isin(['fixed','equal']))&df.name.isin(MAINS)]
    z=d.pivot(index='seed',columns=['name','rule'],values=['rmse','ok20','jerk'])
    s=int((((z-z.mean())/z.std().replace(0.,1.))**2).sum(axis=1).idxmin())
    p=job(s,k,r,pl);p.aim=AIM*rot(np.deg2rad(az))
    print(tag,s,flush=True)
    for rule in ['fixed','equal']:
        for m,(f,kw) in setting(k,r,pl,az,rule).items():
            if m not in MAINS+['Encoder','G_EMA','Pos','Rigid','Contour']:continue
            fn='examples/%s_%s_%s.npz'%(tag,rule,m)
            a=sim(p,f,save=fn,**kw)
            q=df[(df.az==az)&(df.rule==rule)&(df.name==m)&(df.seed==s)]
            if len(q):assert np.allclose(q.iloc[0].rmse,a['rmse'])
    Path('examples/'+tag+'.txt').write_text(str(s))
if __name__=='__main__':
 import sys
 for a in sys.argv[1:]:
    demo(*dict(side=('line',40,'image',0),front=('line',40,'image',90),code=('line',20,'sector',90),fast=('line',40,'sector',90),ramp=('start',20,'sector',90))[a],a)
