from timing import *
df=pd.read_csv('results/high_test.csv')
df=df[df.grid==25]
p=df.pivot(index='seed',columns=['budget','model'],values=['cover','rmse','jerk','jerk500'])
seed=int((((p-p.mean())/p.std())**2).sum(axis=1).idxmin())
print('representative',seed)
vid=dict(seed=seed)
for phase,b in [('slow',.9),('fast',12.)]:
 for m in MODELS[1:]:
    a=df[(df.budget==b)&(df.model==m)]
    z=a[a.seed==seed].iloc[0]
    if b==12.: file=f'out/high/{seed}_{m}.npz'
    else:
        file=f'out/high/{seed}_low_{m}.npz'
        t=sim(seed,m,z.speed,z.gain,'async',save=file)
        assert abs(t['rmse']-z.rmse)<1.e-8
    with np.load(file) as npz:
        tip=npz['tip'][500:]*1000
        e=np.interp(400+(np.arange(1800)+.5)*.1,tip[:,0],tip[:,1]-npz['board_y'][500:]*1.e3)
        assert np.isclose((abs(e)<=1.5).mean()*100,z.cover)
        if phase=='fast' and m=='BA':
            vid.update(y=np.round(npz['board_y'][500:]*1000,4).tolist(),tip=np.round(npz['tip'][500:,1]*1000,4).tolist())
        v=['jerk','jerk500','cover','rmse']
        vid[phase+'_'+m]=dict(err=e.round(7).tolist(),cover_seq=(np.cumsum(abs(e)<=1.5)*100/np.arange(1,1801)).tolist(),avg=a[v].mean().to_dict(),**z[v].to_dict())
        print(phase,m,z.cover,z.jerk,z.jerk500,abs(e).max())
Path('clips/rate').mkdir(exist_ok=True)
Path('clips/rate/data.json').write_text(json.dumps(vid))
Path('results/rate_example.txt').write_text(str(seed))
