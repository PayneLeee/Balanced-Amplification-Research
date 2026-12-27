from pulse import *
def process():
 B=[h for m,p,h in bank(200)]
 result=[]
 for rho in [0,.1,.5,1,2,5,10]:
  b=[h/(np.sqrt(np.linalg.norm(h,axis=1)**2+rho**2*np.linalg.norm(np.diff(h,prepend=0,axis=1),axis=1)**2))[:,None] for h in B]
  for n in (3,5,8,10,15,20,30,40,60):
   t=1-(np.arange(n)+.5)/n
   for k in ('rise','exp'):
    for r in np.geomspace(.01,8,32):
     v=get(k,t,r)
     a,c,d=compare(b,v)
     result.append((float(c-max(a,d)),rho,n,k,r,a,c,d))
  best=max(z for z in result if z[1]==rho)
  print(best)
if __name__=='__main__':process()
