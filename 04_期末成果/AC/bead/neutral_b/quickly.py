from broad import *
def smooth(a,s):
    if s==0:return a
    if s<0:k=1+np.cos(phi)
    else:k=np.exp(-np.minimum(np.arange(16),16-np.arange(16))**2/(2*s*s))
    k=k/k.sum()
    return np.einsum("nti,ij->ntj",a,k[(np.arange(16)[:,None]-np.arange(16))%16])
def fast(A):
    src=np.einsum('ntj,ij->nti',np.einsum('nti,ij->ntj',A,DIR),DIR)/8
    for t in np.geomspace(.012,.3,13):
        Z=biquad(src,linear_map(t))
        a=-.05/20/t
        r=(1+a+a*a*.5)**20
        residual=lfilter([1-r],[1,-r],A-src,axis=1)
        yield ('BA',t,0),Z+residual
        yield ('uncoupled',t,0),lfilter([1-r],[1,-r],A,axis=1)
    for a in 1-np.exp(-.05/np.geomspace(.005,.5,19)):
        yield ('EMA',a,0),lfilter([a],[1,a-1],A,axis=1)
    for o in np.geomspace(3,120,19):
        for z in [.5,.707,1.1,1.5,2.]:
            yield ('IIR2',o,z),biquad(A,iir_map(o,z))
def trial(setting):
  c,e,b=setting;X,Y=rdk2(range(64),c,e,b)
  rows=[]
  for s in [0.,-1.,.5,1,1.5,2,3]:
    for (m,t,z),a in fast(smooth(X,s)):
        P=a.argmax(-1);err=np.minimum((P-Y)%16,(Y-P)%16)
        rows.append([m,t,z,s,(err[:,3:]<=1).mean(),(err[:,3:]*22.5).mean()])
  d=pd.DataFrame(rows,columns=['m','t','z','s','hit','mae'])
  d.to_csv('quick'+str(c)+'_'+str(b)+'.csv',index=False)
  p=d.pivot_table(index='s',columns='m',values='hit',aggfunc='max')
  return str(setting)+'\n'+p.round(4).to_string()
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=3) as pool:
    for a in pool.map(trial,[(.25,24,0),(.5,24,0),(.25,24,.05)]):print(a,flush=True)
