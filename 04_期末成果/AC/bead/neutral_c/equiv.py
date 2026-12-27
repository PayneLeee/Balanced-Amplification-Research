from filters import *
import scipy.signal as sig
from scipy.optimize import least_squares
def transfer(A):
    F=A[:2,:2];B=A[:2,2]
    h0=B[0];h1=(F@B)[0]
    b=np.array([h0,h1-h0*np.trace(F)])
    a=[1,-np.trace(F),np.linalg.det(F)]
    return b*(sum(a)/sum(b)),a
def resp(A):
    b,a=transfer(A)
    return sig.lfilter(b,a,np.r_[1.,np.zeros(100)])
def xfer(A,w):
    return sig.freqz(*transfer(A),worN=w)[1]
def best(tau):
    h=resp(linear_map(tau))
    def dif(params):
        w,z=params
        return resp(iir_map(w,z))-h
    sol=least_squares(dif,[1.6/tau,1.15],bounds=([.5,.5],[150,2.]))
    a,b=transfer(linear_map(tau))
    return [tau*1000,*sol.x,np.sum(abs(sol.fun)),np.linalg.norm(sol.fun)/np.linalg.norm(h),a[1],*h[:3]]
if __name__=='__main__':
 for t in [.012,.02,.03,.04,.05,.06,.072,.08,.10,.13,.15,.20,.30,.40]:print(np.round(best(t),5))
