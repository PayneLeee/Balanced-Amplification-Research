from scan import *
p,H=filters();r=np.fft.irfft(np.hstack([np.ones((H.shape[0],1)),H]),axis=1)[:,:200]
r=np.stack([resp(linear_map(t)) if m=='BA' else t*(1-t)**np.arange(101) if m=='EMA' else resp(iir_map(t,d)) for m,t,d in p.itertuples(index=False,name=None)])
c=np.cumsum(r,axis=1);w=np.linalg.norm(r,axis=1)
times=np.arange(102)
def cross(level,z):
    mask=(z>=level)
    if mask.any():
        i=np.argmax(mask)
        return i+(level-(z[i-1] if i else 0))/(z[i]-(z[i-1] if i else 0))
    return 1000.
for level in [.05,.1,.2,.3,.5,.7,.8,.9,.95,.99]:
    t=np.array([cross(level,z)for z in c])
    curves=[]
    for m in ['BA','EMA','IIR2']:
        curves.append(np.array([np.min(t[(p.m==m)&(w<=lim)],initial=1000.) for lim in np.linspace(.2,.9,71)]))
    u=np.minimum(curves[1],curves[2]);ratio=curves[0]/u
    print('threshold',level,'best ratio %.3f'%ratio.min(),'median %.3f'%np.median(ratio),'best abs %.2f'%(u-curves[0]).max())
