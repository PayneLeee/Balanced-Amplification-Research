"""One seed = one workpiece trajectory and one camera-noise stream. Paired resampling."""
from heldout import *
METS=['cover','rmse','longest','jerk','jerk500','cmd_jerk','flowdev','p95','in05','in10','in15','in20','in25','in30','in40','in50']
def response():
    rows=[]
    for m in MODELS[1:]:
        f=Filter('Linear' if m=='BA' else m,*P[m])
        t=np.arange(400)*F
        h=np.array([f.step(np.array([float(i==0)]))[0] for i in range(len(t))])
        assert abs(h.sum()-1.)<1.e-5
        for hz in [.13,.39,.5,.57]:
            H=np.sum(h*np.exp(-2j*np.pi*hz*t))
            rows.append(dict(model=m,hz=hz,amplitude=abs(H),phase_ms=-np.angle(H)/(2*np.pi*hz)*1000))
    return pd.DataFrame(rows)
def main():
    d=pd.read_csv('results/test.csv')
    assert all(sha(p)==h for p,h in json.load(open('results/manifest.json')).items())
    agg=d.groupby(['phase','model'],sort=False).mean(numeric_only=True).reset_index()
    agg.to_csv('results/summary.csv',index=False)
    assert d[METS].notna().all().all()
    assert d.start.max()<400.05 and d.finish.min()>579.95 and d.tau_ratio.max()<1 and d.margin.min()>0
    a=d.query('phase=="b10"')
    seed=int(Path('results/example.txt').read_text())
    assert choose(a)==seed
    second=response(); second.to_csv('results/filter_lag.csv',index=False)
    rng=np.random.default_rng(684317);n=len(TEST)
    counts=np.array([np.bincount(x,minlength=n) for x in rng.integers(0,n,size=(20000,n))],float)
    ci=[]
    for name,g in d.groupby('phase'):
        members={m:x.sort_values('seed').set_index('seed')[METS] for m,x in g.groupby('model')}
        for m,x in members.items():
            if m=='BA':continue
            assert x.index.tolist()==list(TEST)
            delta=members['BA']-x
            interval=np.percentile(np.einsum('ij,jk->ik',counts,delta.values,optimize=False)/n,[2.5,97.5],axis=0)
            for j,k in enumerate(METS):
                v=delta[k].to_numpy()
                ci.append(dict(phase=name,contrast='BA-'+m,metric=k,mean=v.mean(),lo=interval[0,j],hi=interval[1,j],positive=(v>1e-7).sum(),tied=(abs(v)<=1.e-7).sum(),negative=(v< -1e-7).sum()))
    ci=pd.DataFrame(ci);ci.to_csv('results/paired.csv',index=False)
    chk=dict(n_rows=len(d),min_joint_margin_rad=d.margin.min(),max_torque_fraction=d.tau_ratio.max(),max_height_error_mm=d.maxheight.max(),max_start_offset=abs(d.start-400).max(),max_end_offset=abs(d.finish-580).max(),equiv_mm=a.equiv_mm.max(),poserr=a.poserr.mean(),min_match=1.)
    x_grid=400+(np.arange(1800)+.5)*.1
    def extract(i,m):
        with np.load('out/test/%d_%s.npz'%(i,m)) as z:
            t=z['tip'][500:]*1000
            return np.interp(x_grid,t[:,0],t[:,1]-z['board_y'][500:]*1.e3)
    all_err=np.array([[extract(i,m) for m in MODELS] for i in TEST])
    np.savez_compressed('results/paths.npz',error_mm=all_err,x_mm=x_grid-400,seed=np.array(list(TEST)),model=np.array(MODELS))
    for j,m in enumerate(MODELS):
        sel=a.query('model==@m').sort_values('seed')
        assert np.allclose(np.mean(np.abs(all_err[:,j])<=1.5,axis=1)*100,sel.cover)
        assert np.allclose(np.mean(all_err[:,j]**2,axis=1)**.5,sel.rmse)
    for s in TEST:
        b,cam,pred=scenario('weave',s,.2)
        chk['min_match']=min(chk['min_match'],cam['match_score'].min().item())
    Path('results/qa.json').write_text(json.dumps(chk,indent=2))
    print(chk)
    print(agg.pivot(index='phase',columns='model',values='cover').round(2))
    print(agg.pivot(index='phase',columns='model',values='jerk').round(3))
    print(agg.query('phase=="b10"')[['model','rmse','cover','longest','flowdev','jerk','jerk500','cmd_jerk']].round(4).to_string(index=False))
    print(ci.query('phase=="b10" and metric in ("cover","rmse","longest","jerk")').round(4).to_string(index=False))
    print(second.query("hz==.5"))
    vid={m:dict(err=np.round(extract(seed,m),6).tolist(),**a.query('seed==@seed and model==@m').iloc[0][METS].to_dict(),avg=agg.query('phase=="b10" and model==@m').iloc[0][METS].to_dict()) for m in MODELS}
    with np.load(f'out/test/{seed}_BA.npz') as z:
        vid.update(seed=seed,y=np.round(z['board_y'][500:]*1000,4).tolist(),tip=np.round(z['tip'][500:,1]*1000,4).tolist())
    Path('results/clip.json').write_text(json.dumps(vid,ensure_ascii=False))
if __name__=='__main__': main()
