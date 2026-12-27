from scipy.optimize import least_squares
from scipy.linalg import expm
import numpy as np
def ker(tau,model='BA',z=1.,N=1200):
 A=np.array([[2.2,-3.36,1.],[3.2,-4.36,.25],[0.,0.,0.]]) if model=='BA' else np.array([[0.,1.,0.],[-1.,-2*z,1.],[0.,0.,0.]])
 M=expm(A/tau);w,V=np.linalg.eig(M[:2,:2]);p=V[0,:]*(np.linalg.inv(V)@M[:2,2]);k=(p@w[:,None]**np.arange(N)).real
 return k/(3.52/1.16 if model=='BA' else 1.)
if __name__=='__main__':
 for tau in [.3,.5,.8,1,1.2,1.5,2,3,5,7,10,15]:
  k=ker(tau)
  out=least_squares(lambda p:k-ker(p[0],model='lp',z=p[1]),[.75*tau,1.1],bounds=([.001,.1],[1e3,5.]))
  h=ker(out.x[0],model='lp',z=out.x[1])
  print(tau,out.x.round(3),100*round(np.linalg.norm(h-k)/np.linalg.norm(k),4),100*round(np.max(np.abs((k-h).cumsum())),5))
