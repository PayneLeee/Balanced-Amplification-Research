from slip import *
from scipy.signal import lfilter
def arrh(h,rho):
 return h/np.sqrt(np.sum(lfilter([1],[1,-rho],h,axis=-1)**2,axis=1))[:,None]
print('stationary AR(1)')
for fps in [100,200]:
 d=fps//5
 b=bank(fps);v=1-np.exp(-3*(1-(np.arange(d)+.5)/d))
 for rho in [-.8,-.5,-.3,0,.1,.25,.5,.7,.9]:
  q=[]
  for k,h in b.items():
   x=arrh(h,rho)
   q.append(np.max(x[:,:d]@v))
  print(fps,rho,np.round(q,3),round(q[1]/max(q[0],q[2])-1,3))
