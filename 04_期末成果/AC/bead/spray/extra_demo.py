from confirm import *
def choose():
 d=pd.read_csv('results/replicate.csv')
 z=d[(d.pattern=='cluster')&d.name.isin(MAINS)].pivot(index='seed',columns='name',values=['rmse','ok20','jerk'])
 s=int((((z-z.mean())/z.std())**2).sum(axis=1).idxmin())
 records=d[(d.pattern=='cluster')&(d.seed==s)].set_index('name')
 print('demo',s,records[['rmse','ok20','jerk']].round(3).to_string(),flush=True)
 p=job(s,'line',20,'sector');p.aim=AIM*rot(np.pi/2)
 for m in MAINS+['G_EMA','Encoder','Rigid','Open','Energy','MeanSat','Contour','BA512','Range','Pos']:
    kw=records.loc[m][['tau','z','gain','gate','cap']].astype(float).fillna(0).to_dict()
    kw['cap']=kw['cap'] or 10.
    r=sim(p,m if m!='Range' else 'BA16',save='examples/new_'+m+'.npz',**kw)
    assert np.isclose(records.loc[m].rmse,r['rmse'])
 Path('examples/new.txt').write_text(str(s))
if __name__=='__main__':choose()
