from probe import *
def bank(N=512):
 groups=[]
 for k in ['EMA','BA','LP']:
  vals=[]
  if k=='EMA':
   for tau in np.geomspace(.2,120,100):
    a=np.exp(-1/tau);vals.append((tau,0,(1-a)*a**np.arange(N)))
  elif k=='BA':
   for tau in np.geomspace(.2,120,100): vals.append((tau,0,ker(tau,N=N)))
  else:
   for tau in np.geomspace(.025,120,100):
    for z in np.geomspace(.25,6.,40): vals.append((tau,z,ker(tau,model='lp',z=z,N=N)))
  groups.append((k,np.asarray([[u,v] for u,v,h in vals]),np.asarray([h for u,v,h in vals])))
 return groups
if __name__=='__main__':
 b=bank(512)
 for n in [1,2,3,4,5,8,10,15,20,30,60]:
  print(n,end=' ')
  for m,p,h in b:
   A=h[:,:n].sum(1)/np.linalg.norm(h,axis=1)/np.sqrt(n)
   print(m, np.round(A.max(),4),p[A.argmax()].round(2),end=' ')
  print()
