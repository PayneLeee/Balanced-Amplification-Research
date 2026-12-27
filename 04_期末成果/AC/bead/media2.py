from timing import *
d=pd.read_csv('results/time_test.csv')
pub=Path('clips/async');pub.mkdir(exist_ok=True)
s=int(Path('results/timing_example.txt').read_text())
print(s)
vid=dict(seed=s)
for phase in ['frozen','tuned']:
  for m in ['EMA','BA','IIR2']:
    a=d[(d['mode']=='async')&(d.budget==.9)&(d.model==m)&(d.selection==phase)]
    z=a[a.seed==s].iloc[0];file='out/timing/%d_%s.npz'%(s,m)
    if phase=='tuned':
        file='out/timing/%d_ret_%s.npz'%(s,m)
        t=sim(s,m,z.speed,z.gain,'async',save=file)
        assert abs(t['rmse']-z.rmse)<1e-8
    with np.load(file) as npz:
        tip=npz['tip'][500:]*1000
        e=np.interp(400+(np.arange(1800)+.5)*.1,tip[:,0],tip[:,1]-npz['board_y'][500:]*1.e3)
        assert np.isclose((abs(e)<=1.5).mean()*100,z.cover)
        v=['jerk','cover','rmse']
        vid[phase+'_'+m]=dict(err=e.round(7).tolist(),cover_seq=(np.cumsum(abs(e)<=1.5)*100/np.arange(1,1801)).tolist(),avg=a[v].mean().to_dict(),**z[v].to_dict())
        print(phase,m,z.cover,z.jerk,abs(e).max())
(pub/'data.json').write_text(json.dumps(vid))
