from engine import *
from pathlib import Path
from collections import OrderedDict
def get_scene(s,kind):
    n=16;j=.1;sc=1.;name=kind
    if kind.startswith('grid'):
        _,n,j=kind.split('_');n=int(n);j=float(j);name='index'
    if kind in ('half','x15','double','balancedindex'):
        name='index';sc={'half':.5,'x15':1.5,'double':2.,'balancedindex':1.}[kind]
    if kind=='strong':sc=2.
    c,a,l,o,p,v=scene(s,name,n,j)
    if kind=='balancedindex':
        # Mirror feature pairs, keeping center kinematics, spin and individual localization noise.
        xy=c[::25,None,:]
        first=l[:8];tt=a[::25,None,None]
        state=np.cos(tt)*first+np.sin(tt)*np.stack([-first[:,1],first[:,0]],axis=-1)
        o=np.concatenate([state,-state],axis=1)+xy+np.random.default_rng([s,99137]).normal(0,j,(len(xy),16,2))
        v=np.diff(o,axis=0,prepend=o[:1]);l=np.r_[first,-first]
    return c,a,l,o,p,v*sc,sc
def prep(d,dense=False):
    c,a,l,pts,p,v,sc=d
    u=encode(v,16);w=v.mean(1);single=encode(w[:,None,:],16)
    # Preserve the first harmonic and DC; remove directional variation of the residual (even harmonics).
    iso=single+(u-single).mean(1,keepdims=True)
    assert np.allclose(iso.mean(1),u.mean(1)) and np.allclose(iso@directions(16),u@directions(16))
    ma,mb,phase=rigid(pts)
    offset=ma-p[:-1]
    spin=(np.cos(phase)-1)[:,None]*offset+np.sin(phase)[:,None]*np.stack([-offset[:,1],offset[:,0]],axis=-1)
    geo=sc*np.vstack([np.zeros(2),mb-ma-spin])
    dv=sc*np.diff(p,axis=0,prepend=p[:1])
    return dict(U=u,flow=v,mean=w,single=single,iso=iso,rot=geo,dpos=dv,sc=sc)
def est(x,m,b=.072,z=0.,cap=10.):
    w=x['mean'];sc=x['sc'];diag=np.zeros((len(w),2))
    if m=='EMA':y=ema(w,b)
    elif m=='IIR2':y=biquad(w,iir_map(b,z))
    elif m=='BA4':y=four(w,b)
    elif m=='Open':y,diag=full(x['U'],b,1e9)
    elif m=='BA16':y,diag=full(x['U'],b,cap)
    elif m=='BA512':y,diag=full(encode(x['flow'],512),b,cap)
    elif m=='BA8':y,diag=full(encode(x['flow'],8),b,cap)
    elif m=='RingMean':y,diag=full(x['single'],b,cap)
    elif m=='Energy':y,diag=full(x['iso'],b,cap)
    elif m=='Clip':y=four(radial(w,z),b)
    elif m=='After':y=radial(four(w,b),z)
    elif m=='VarGate':
        spread=np.sqrt(((x['flow']-w[:,None])**2).sum(-1).mean(1))
        y=four(w/(1+(spread[:,None]/z)**2),b)
    elif m=='Rigid':y=four(x['rot'],b)
    elif m=='Dpos':y=four(x['dpos'],b)
    elif m=='Pos':y=0*w
    elif m=='EnergyLP':y=biquad(w/(1+(np.sqrt(((x['flow']-w[:,None])**2).sum(-1).mean(1))[:,None]/cap)**2),iir_map(b,z))
    else:raise ValueError(m)
    return y/sc,diag
def common(m):
    return dict(EMA=(.29,0.,10.),IIR2=(20.,1.1,10.),Clip=(.072,3.,10.),After=(.072,3.,10.),VarGate=(.072,3.,10.)).get(m,(.072,0.,10.))
NAMES=['EMA','IIR2','BA4','Open','BA16','BA512','RingMean','Energy','Clip','After','VarGate','Rigid','Dpos','Pos']
if __name__=='__main__':
 for kind in ['normal','index','fast','turn','strong','spin']:
    rows=[]
    for s in range(16):
        dd=get_scene(s,kind);x=prep(dd);p=dd[4];c=dd[0]
        for m in NAMES:
            y,g=est(x,m,*common(m))
            tip=basis(.48*p+y,p[0])
            rows.append(dict(model=m,s=s,sat=(g[:,1]>0).mean(),**score(c,tip)))
    print(kind,flush=True);print(pd.DataFrame(rows).groupby('model')[['rmse','jerk500','in2','sat']].mean().round(3).to_string(),flush=True)
