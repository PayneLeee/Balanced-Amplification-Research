from sense import *
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
from itertools import product
import json
dev=range(16)
clib=ct.CDLL(str(Path(__file__).with_name('approx.so').resolve()))
clib.loss.argtypes=[ct.c_int,ct.c_int,P,ct.c_double,ct.c_double,P]
clib.loss.restype=None
# architecture grid; extra degrees for LP, BA16 fixed cap calibrated once with non-rotating part
const=np.geomspace(.012,.6,15).tolist()+[.072]
def params(m,wide=False):
    if m in ('Encoder','Pos'):return [(0.,0.,0.)]
    if m=='LP':
        return [(b,z,0.) for b in np.geomspace(2,110,21 if wide else 12) for z in ([.12,.2,.35,.45,.6,.707,.85,1.,1.1,1.5,2.,2.8,3.5] if wide else [.2,.45,.707,1.1,1.8,2.8]) if b*z<275]+[(20.,1.1,0.)]
    if m.endswith('EMA'):
        return [(b,0.,g) for b in ([.02,.04,.06,.1,.16,.22,.29,.4,.5,.65,.8,1.] if not wide else np.r_[np.arange(1,51)/50.,.29]) for g in ([2.,4.,6.,10.,20.] if m.startswith('G_') else [0.])]
    if m in ('Rigid','Contour'):return [(t,0.,0.) for t in const]
    return [(t,0.,0.) for t in const]
def jmat():
    L=matrix();M=np.diff(L[START:],axis=0,n=3)*.001/dt**3
    return np.einsum('it,ik->tk',M,M,optimize=False)/len(M)
J=jmat()
def gridrow(p,m,par,scale=1.,cap=10.,gains=np.arange(21)*.1,azs=(0.,90.)):
    # Motion and jerk coefficient of gain in 0..2. Unchanged fallback is g=0.
    ys=np.stack([sense(p,m,b,z,gate=g,scale=scale,cap=cap)[0] for b,z,g in par])
    ref=KP*(p.pos-p.pos[0])
    q=np.einsum('ik,mkj->mij',J,ys,optimize=False)
    j2=np.sum(ys*q,axis=(1,2));j1=2*np.sum(q*ref,axis=(1,2));j0=np.einsum('ij,jk,ki',ref.T,J,ref,optimize=False)
    ix=np.arange(START+5,len(T)-1,10)
    L=matrix()[ix]
    M=np.einsum('tf,mfd->mtd',L,ys,optimize=False)
    resid=p.pos[0]-p.c[ix]+np.einsum('tf,fd->td',L,ref,optimize=False)
    g=np.array([1.]) if m in ('Encoder','Pos') else gains
    err=M[:,None,:,:]*g[:,None,None]+resid
    ss=(err**2).sum(-1).mean(-1)
    j=j2[:,None]*g**2+j1[:,None]*g+j0
    cs=np.cos(p.angle[ix]);sn=np.sin(p.angle[ix])
    mat=np.array([[cs,-sn],[sn,cs]]).transpose(2,0,1)
    out=[]
    for az in azs:
        loc=np.einsum('mntj,tju->mntu',err+AIM*rot(np.deg2rad(az)),mat,optimize=False)
        loss=np.zeros((len(par),len(g)))
        clib.loss(loss.size,len(ix),np.ascontiguousarray(loc),WIDTH,Q,loss)
        out.append(np.c_[np.full(loss.size,az),np.repeat(np.array(par),len(g),axis=0),np.tile(g,len(par)),loss.ravel(),j.ravel(),ss.ravel()])
    r=pd.DataFrame(np.vstack(out),columns=['az','b','z','gate','gain','loss','jsq','errsq']);r['name']=m;r['seed']=p.seed
    return r
def sample(seed,mode,rpm,plugin='image',speed=50.,**kw):
    p=center_motion(seed,mode,rpm,speed,cam=plugin!='geo',**kw)
    if plugin=='bolts':p.flow=p.flow[:,:8];p.obs=p.obs[:,:8]
    if plugin=='marks':p.flow=p.flow[:,8:];p.obs=p.obs[:,8:]
    return p
def sweep(cfg):
    seed,mode,rpm,plugin,scale,wide,methods=cfg;p=sample(seed,mode,rpm,plugin)
    f=pd.concat([gridrow(p,m,params(m,wide),scale=scale) for m in methods])
    f['mode']=mode;f['rpm']=rpm;f['plugin']=plugin;f['scale']=scale
    return f
keys=['mode','rpm','plugin','scale','az','name','b','z','gate','gain'];fields=['loss','jsq','errsq']
def choose(d,keys=keys,factor=1.20,objective='loss'):
    a=d.groupby(keys,as_index=False,sort=False)[fields].mean()
    pos=a[a.name=='Pos'].copy().drop_duplicates(keys[:-5])
    b=a.merge(pos[keys[:-5]+['jsq']].rename(columns={'jsq':'limit'}),on=keys[:-5])
    b['limit']*=factor**2
    b=b.loc[b.jsq<=b.limit+1e-7].sort_values([objective,'jsq','gain']).drop_duplicates(keys[:-4]).sort_values(keys[:-4])
    b['rms']=100*b.loss**.5;b['jerk']=b.jsq**.5;b['err']=b.errsq**.5
    return b.reset_index(drop=True)
if __name__=='__main__':
 start=monotonic();methods=['Pos','Encoder','BA16','BA4','LP','EMA','G_EMA']
 with ProcessPoolExecutor(5) as ex:
    jobs=[(s,'line',rpm,'image',sc,False,methods) for s in range(8) for rpm in [20,40] for sc in [.25,.5,1.]]
    d=pd.concat(ex.map(sweep,jobs))
 b=choose(d)
 b.to_csv('tmp/p3.csv',index=False)
 print(monotonic()-start)
 print(b.pivot(index=['rpm','scale','az'],columns='name',values='rms').round(3))
 print(b.pivot(index=['rpm','scale','az'],columns='name',values='gain').round(3))
