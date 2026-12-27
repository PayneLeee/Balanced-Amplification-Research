from sat import *
def inspect(z,kind):
 rows=[]
 for key in z:
  V=z[key].astype(float)
  U=encode(V) if V.ndim==3 else V
  Y=np.einsum('ti,ij->tj',U,D)/4
  clean=encode(Y[:,None,:])
  assert np.max(abs(np.einsum('ti,ij->tj',clean-U,D)/4))<1.e-8
  nrm=lambda x:np.linalg.norm(x,axis=-1)
  for factor in ([1] if V.ndim==3 else [1,4]):
    z1,d1=full(U*factor)
    z2,d2=full(clean*factor)
    z3=red(Y*factor)
    for j in range(len(Y)):
     rows.append(dict(stage=kind,key=key,t=j,factor=factor,mu=nrm(Y[j]),energy=U[j].mean(),mix=U[j].mean()-clean[j].mean(),sat=d1[j]>0,clean_sat=d2[j]>0,norm=nrm(z1[j])/factor,mean_sub=nrm(z2[j])/factor,ref=nrm(z3[j])/factor,
        sat_diff=nrm(z1[j]-z3[j])/factor,shape_diff=nrm(z1[j]-z2[j])/factor,shape_nrm=(nrm(z1[j])-nrm(z2[j]))/factor))
 return rows
if __name__=='__main__':
 root=Path('../../../../tmp/ba_modes/experiment')
 rows=inspect(np.load(root/'optical_flow.npz'),'video')+inspect(np.load(root/'control.npz'),'charge')
 d=pd.DataFrame(rows)
 d.to_csv('actual.csv',index=False)
 print(d.groupby(['stage','factor']).agg({'sat':['sum','size'],'clean_sat':['sum'],'mu':['mean','max'],'sat_diff':['mean','max'],'shape_diff':['mean','max'],'shape_nrm':['mean','min','max']}).round(4).to_string())
 for m,dd in d.groupby(['stage','factor']):
    print(m,'RMS',np.sqrt((dd.sat_diff**2).mean()),np.sqrt((dd.shape_diff**2).mean()),'max',dd.loc[dd.shape_diff.idxmax(),['key','t']].tolist())
