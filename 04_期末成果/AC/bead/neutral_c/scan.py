from equiv import *
import pandas as pd
from itertools import product
L=512
w=(np.arange(L)+.5)*np.pi/L
q=np.exp(-1j*w)
def filters():
 p=pd.DataFrame([('BA',t,0.)for t in np.geomspace(.007,.5,96)]+[('EMA',a,0.) for a in np.linspace(.005,.999,120)]+[('IIR2',o,d)for o,d in product(np.geomspace(1,100,96),[.4,.5,.6,.707,.8,.9,1.,1.1,1.25,1.4,1.6,1.8,2.,2.5,3.,3.5])],columns=['m','p','d'])
 p=p[(p.m!='IIR2')|(p.p*p.d<=270)].reset_index(drop=True)
 H=np.stack([xfer(linear_map(t),w) if m=='BA' else t/(1-(1-t)*q) if m=='EMA' else xfer(iir_map(t,d),w) for m,t,d in p.itertuples(index=False,name=None)])
 return p,H
def bench(p,H):
 tests=[];spect=[]
 for f,kind in product([.1,.25,.5,1,2,3,4],('tone','ou','acc','smooth')):
  nu=f*np.pi/10
  s=np.exp(-.5*((w-nu)/(.2*nu))**2) if kind=='tone' else 1/(1+(w/nu)**2)**dict(ou=1,acc=2,smooth=4)[kind]
  s/=s.sum()
  for n,noise in product([0.,.5,-.5,.9,-.9],('pos','flow')):
   a=1/abs(1-n*q)**2*(abs(1-q)**2 if noise=='pos' else np.ones(L))
   tests.append((f,kind,n,noise));spect.append([s,a/a.sum()])
 spect=np.array(spect)
 snrs=np.geomspace(.001,100,33)
 out=[]
 for lead in [0.,.5,1.,2.,4.]:
  goal=np.exp(1j*lead*w)
  bias=np.einsum("ij,kj->ik",abs(H-goal)**2,spect[:,0],optimize=False)
  var=np.einsum("ij,kj->ik",abs(H)**2,spect[:,1],optimize=False)
  for noise in snrs:
   err=np.sqrt(bias+noise**2*var)
   best={m:idx[err[idx].argmin(axis=0)]for m,idx in p.groupby('m').indices.items()}
   for j,t in enumerate(tests):
    out.append([lead,*t,noise,*[err[best[m][j],j] for m in ['BA','EMA','IIR2']],*[best[m][j] for m in ['BA','EMA','IIR2']]])
 df=pd.DataFrame(out,columns=['lead','hz','kind','AR','noise','rms','BA','EMA','IIR2','iBA','iEMA','iIIR'])
 df['gain']=100*(1-df.BA/df[['EMA','IIR2']].min(axis=1))
 return df
if __name__=='__main__':
 p,H=filters();p.to_csv('grid.csv',index=False)
 df=bench(p,H)
 df.to_csv('screen.csv',index=False)
 for d in [df,df.query('AR==0'),df.query('AR==0 and rms<2 and kind!="tone"')]:
  print(d.groupby('lead').gain.agg(['min','median','max']))
  print(d.loc[d.groupby('kind').gain.idxmax()].round(4).to_string(index=False))
