from sat import *
import json
def actual():
 root=Path('../../../../tmp/ba_modes/experiment')
 runs=Path('../../../engineering/runs')
 data=[]
 for k,z in [('video',np.load(root/'optical_flow.npz')), ('arms',np.load(root/'control.npz'))]:
    for name,r in z.items():
        if k=='video':
            U=encode(r.astype(float))
            gt=np.array(json.loads((root.parents[1]/'ba_movies'/'raw'/(name+'.json')).read_text())['pos'])[:,0]
            truth=np.diff(gt,axis=0)
        else:
            a=np.load(runs/name/'trajectory.npz')
            U=r
            assert np.allclose(U,a['U'])
            p=a['true_pixel'][:-1]
            truth=np.diff(p,axis=0,prepend=p[0:1])
        means=np.einsum('ti,ij->tj',U,D)/4
        clean=encode(means[:,None])
        for f in ([1.] if k=='video' else [1.,4.]):
            for m,y in [('mean',means),('linear',red(means)),('capped',full(U*f)[0]/f),('mean_only',full(clean*f)[0]/f)]:
                e=np.linalg.norm(y-truth,axis=1)
                data.append(dict(group=k,name=name,factor=f,model=m,rmse=np.sqrt((e**2).mean()),mae=e.mean(),p95=np.percentile(e,95),ground=np.linalg.norm(truth,axis=1).mean()))
 d=pd.DataFrame(data)
 d.to_csv('scoretruth.csv',index=False)
 print(d.groupby(['group','factor','model'])[['rmse','mae','p95','ground']].mean().round(5))
 for k,u in d.groupby(['group','factor']):
    table=u.pivot(index='name',columns='model',values='rmse')
    print(k, (table.capped-table.mean_only).describe().round(5).to_string(), (table.capped<table.mean_only-1e-8).sum(), (table.capped<table.linear-1e-8).sum())
if __name__=='__main__':actual()
