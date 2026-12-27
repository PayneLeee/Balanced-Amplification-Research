from scan import *
def get(k,t,r):
 if k=='rise':return np.minimum(1,t/r)
 if k=='fall':return np.maximum(0,1-r*t)
 if k=='plateau':return np.minimum(1,(1-t)/r)
 if k=='tri':return 1-abs(t-r)
 if k=='bell':return np.sin(np.pi*t)**r
 if k=='relax':return np.exp(-r*t)
 if k=='mom':return t*np.exp(-r*t)
 if k=='wind':return np.minimum(1,t/r)*np.minimum(1,(1-t)/r)
 if k=='exp':return 1-np.exp(-r*t)
def compare(b,v):
 return [np.max(np.einsum('i,ji->j',v,h[:,:len(v)]))/np.linalg.norm(v) for h in b]
def best():
 b=[h/np.linalg.norm(h,axis=1)[:,None] for m,p,h in bank(150)]
 result=[]
 for n in (3,5,8,10,15,20,30,40,60):
  t=1-(np.arange(n)+.5)/n
  for k in ('rise','fall','plateau','tri','bell','relax','mom','wind','exp'):
   for r in np.geomspace(.01,8,64):
    if k in ('tri','wind') and r>=1: continue
    v=get(k,t,r)
    if np.linalg.norm(v)==0:continue
    a,c,d=compare(b,v)
    result.append((c-max(a,d),n,k,r,a,c,d))
 for k in set(r[2]for r in result):print(max(r for r in result if r[2]==k))
if __name__=='__main__':best()
