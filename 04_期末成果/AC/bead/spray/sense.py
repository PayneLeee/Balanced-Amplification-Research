from paint import *
def sense(p,name,tau=None,z=None,gate=5.,scale=1.,cap=10.):
    # Input 1 pixel per mm. In fused settings observe motion relative to carrier displacement.
    rel=name.startswith('F_');m=name[2:] if rel else name
    base=p.enc if rel else np.zeros_like(p.enc)
    v=(p.flow-base[:,None])*scale
    w=v.mean(1)
    sd=np.sqrt(np.sum((v-w[:,None])**2,axis=2).mean(axis=1))
    if m.startswith('G_'):
        w=w/(1+(sd/gate)**2)[:,None];m=m[2:]
    if m=='Pos':return w*0,0
    if m=='Encoder':return p.enc,0
    if m=='Contour':
        w=(np.diff(p.pos,axis=0,prepend=p.pos[:1])-base)*scale
        m='BA4'
    if m=='Rigid':
        # Least-squares rigid-motion subtraction from correspondences and observed center.
        x=p.obs[:-1];y=p.obs[1:];a=x.mean(1);b=y.mean(1)
        A=x-a[:,None];B=y-b[:,None]
        ang=np.arctan2((A[:,:,0]*B[:,:,1]-A[:,:,1]*B[:,:,0]).sum(1),(A*B).sum((1,2)))
        r=a-p.pos[:-1];dr=(np.cos(ang)-1)[:,None]*r+np.sin(ang)[:,None]*np.stack([-r[:,1],r[:,0]],axis=1)
        w=(np.vstack([np.zeros(2),b-a-dr])-base)*scale;m='BA4'
    sat=0.
    if m=='BA4':out=four(w,tau or .072)
    elif m=='EMA':out=ema(w,tau or .29)
    elif m=='LP':out=biquad(w,iir_map(tau or 20.,z or 1.1))
    else:
        assert m in ['BA16','Open','Energy','MeanSat','BA512','BA8'],m
        n={'BA512':512,'BA8':8}.get(m,16);u=encode(v,n)
        if m in ['Energy','MeanSat']:
            single=encode(w[:,None],16)
            u=single+(u-single).mean(1,keepdims=True) if m=='Energy' else single
        out,diag=full(u,tau or .072,1e9 if m=='Open' else cap)
        sat=np.mean(diag[START//25:-1,1]>0)*100.
    return out/scale,sat
def est_motion(p,n,gain=1.,**kw):
    mov,sat=sense(p,n,**kw)
    return gain*mov+(p.enc if n.startswith('F_') else 0),sat
def sim(p,n,save=None,**kw):
    mov,sat=est_motion(p,n,**kw);r=dynamics(p,mov)
    score=evaluate(p,r)
    if save is not None:render_data(p,r,save,dict(motion=mov,seed=p.seed,method=n))
    return dict(seed=p.seed,scene=p.mode,name=n,sat=sat,**score)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
