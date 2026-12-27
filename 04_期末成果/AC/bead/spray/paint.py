"""Analytic, surface-normal Gaussian density. Radial/azimuthal midpoint quadrature in the material frame."""
from cell import *
from scipy.special import i0e
def region(inner,outer,n):return inner+(np.arange(n)+.5)*(outer-inner)/n
def perfect(rad,sig=WIDTH,aim=AIM):
    return np.exp(-.5*((rad-aim)/sig)**2)*i0e(rad*aim/sig**2)/(2*np.pi*sig**2)
def dose(sig=WIDTH,aim=AIM):
    r=region(Rin,Rout,5000)
    return 1./np.average(perfect(r,sig,aim),weights=r)
Q=dose()
def local_hit(p,hit):
    d=hit*1000-p.c
    a=p.angle
    return np.column_stack((d[:,0]*np.cos(a)+d[:,1]*np.sin(a),d[:,1]*np.cos(a)-d[:,0]*np.sin(a)))
@lru_cache(None)
def surface(nr=24,na=120,all_face=False):
    rad=region(0,60,nr) if all_face else region(Rin,Rout,nr)
    a=region(0,2*np.pi,na); z=(rad[:,None,None]*rot(a)[None]).reshape(-1,2)
    return z[:,0].copy(),z[:,1].copy(),rad
def field(x,y,points,width=WIDTH,qty=Q):
    z=-.5/width**2
    r=(x*x+y*y)*z
    # Chunk time to keep temporary storage bounded.
    v=np.zeros_like(x)
    for i in range(0,len(points),24):
        b=points[i:i+24]
        E=(-2*z*b[:,0,None])*x+(-2*z*b[:,1,None])*y
        E+=r; E+=(np.sum(b*b,axis=1)*z)[:,None];np.exp(E,out=E)
        v+=E.sum(axis=0)
    return v*qty/(2*np.pi*width**2)
def coating(local,nr=24,na=144,step=6,width=WIDTH,qty=Q):
    x,y,r=surface(nr,na)
    assert 1500%step==0 and step%2==0
    points=local[START+step//2:-1:step]
    return (field(x,y,points,width,qty)/len(points)).reshape(nr,na),r
def metrics(H,r):
    w=(r/r.sum()/H.shape[1])[:,None]
    av=np.sum(H*w)
    def mean(b):return (b*w).sum()*100
    a=dict(mean=av,rmse=100*np.sqrt(np.sum(w*(H-1)**2)),cv=100*np.sqrt(np.sum(w*(H-av)**2))/av,
           low=mean(H<.8),high=mean(H>1.2),eff=100*np.pi*(Rout**2-Rin**2)*av/Q,
           minH=np.min(H),maxH=np.max(H))
    for i in [10,15,20,25,30]:a['ok%d'%i]=mean(abs(H-1)<=i/100.)
    return a
def render_data(p,r,out,extra=None):
    local=local_hit(p,r['hit']); ft=np.arange(91)/30
    x,y,rads=surface(80,180,True)
    V=np.zeros((len(ft),80,180));last=0
    for j in range(1,len(ft)):
        # Integrate full 500 Hz dose up to closest physics tick
        n=int(round(ft[j]/dt));src=local[START+last:START+n+1]
        new=field(x,y,(src[:-1]+src[1:])*.5).reshape(80,180)/1500
        new[rads<17,:]=0
        V[j]=V[j-1]+new;last=n
    H,rs=coating(local,48,240,2)
    np.savez_compressed(out,**r,aim=p.aim*.001,t=T,center=p.c*.001,angle=p.angle,spray=(T>=0)&(T<3),ft=ft,coat=V.astype('float32'),ring=H,local=p.local*.001,chain=p.chain*.001,pos=p.pos*.001,flow=p.flow*.001,**(extra or {}))
def evaluate(p,r):
    local=local_hit(p,r['hit']);H,rads=coating(local)
    return dict(**metrics(H,rads),track=rms(r['hit'][START:-1]*1e3-p.c[START:-1]-p.aim),radial=np.sqrt(np.mean((np.linalg.norm(local[START:-1],axis=1)-AIM)**2)),jerk=jerk(r['tip']),jerk20=rms(np.diff(r['tip'][START::25],axis=0,n=3)/F**3),margin=r['margin'],ratio=r['ratio'],maxz=np.max(abs(r['tip'][:,2]-HEIGHT))*1e3)
if __name__=='__main__':
 import time
 p=center_motion(7)
 r=dynamics(p,p.enc)
 print(AIM,Q,metrics(np.repeat(perfect(region(33,49,1000))[:,None]*Q,2,axis=1),region(33,49,1000)))
 print(evaluate(p,r))
 start=time.time();render_data(p,r,'tmp/check.npz');print(time.time()-start)
