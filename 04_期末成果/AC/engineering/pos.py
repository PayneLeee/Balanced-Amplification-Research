from filters import *
import pandas as pd
data=[dict(np.load(f'dev/{i}.npz'))for i in [10,11,12,13,40,41,42,43]]
def tune(m):
    rows=[]
    for p,z in configs(m):
        errs=[]
        for a in data:
            filt=Filter(m,p,z)
            ff=np.stack([filt.step(r[:2],not bad) if not bad else filt.step(np.zeros(2),False)*0 for r,bad in zip(a['raw_position'],a['jump_rejected'])])
            np.clip(ff,-1,1,out=ff)
            ff/=np.maximum(1,np.linalg.norm(ff,axis=1,keepdims=True)/.02)
            e=ff[40:] - np.diff(a['target'][:,:2],axis=0)[39:-1]
            errs.append(1000*np.sqrt((e*e).sum(1).mean()))
        rows.append([m,p,z,np.mean(errs)])
    return rows
if __name__=='__main__':
    d=pd.DataFrame(tune('KFpos')+tune('ABpos'),columns='model p z rmse'.split())
    d.to_csv('pos_dev.csv',index=False)
    print(d.loc[d.groupby('model').rmse.idxmin()])
