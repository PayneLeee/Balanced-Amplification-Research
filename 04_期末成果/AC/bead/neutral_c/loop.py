from scan import *
def dyn(kp,rate):
    a0=(1-.002*rate);a=a0**25;h=.002*a0*(1.-a)/(1.-a0)
    b0=(.05-h)/.05; b1=(h-a*.05)/.05
    plant=(q*b0+q*q*b1)/(1+q*(-(1+a)+kp*b0)+(a+kp*b1)*q*q)
    return plant
def benchloop(p,H,kp,rate):
    tests=[];spect=[]
    for f,kind in product([.15,.25,.5,1,2],('tone','ou','acc','smooth')):
        nu=f*np.pi/10
        s=np.exp(-.5*((w-nu)/(.2*nu))**2) if kind=='tone' else 1/(1+(w/nu)**2)**dict(ou=1,acc=2,smooth=4)[kind]
        s/=s.sum()
        for n in [0.,.5,-.5]:
            a=1/abs(1-n*q)**2
            for noise in [.002,.01,.03,.1,.3]:
                tests.append((f,kind,n,noise));spect.append([s,a/a.sum()*noise**2])
    spect=np.array(spect)
    a=spect[:,0];b=spect[:,1]
    P=dyn(kp,rate);y0=kp*P;y1=H*(P*(1-q))
    def coeff(y0,y1,goal):
        def mm(x,y):
            z=np.einsum('...k,jk->...j',x,y,optimize=False)
            assert np.isfinite(z).all()
            return z
        c=(mm(abs(y0-goal)**2,a)+mm(abs(y0)**2,b))[None,:]
        h=mm((y1*np.conj(y0-goal)).real,a)+mm((y1*np.conj(y0)).real,b)
        k=mm(abs(y1)**2,a+b)
        return k,h,c
    def opt(kk,hh,cc):
        out=[]
        for budget in [1.,1.1,1.25,1.5,1.75,2.,2.5,3.,4.,5.,7.,10.,100.]:
            xmax=(np.sqrt(hh**2+kk*cc*(budget**2-1))-hh)/kk
            x=np.minimum(np.clip(-h/k,0,2),xmax)
            err=np.sqrt(k*x**2+2*h*x+c)
            best={m:idx[err[idx].argmin(axis=0)]for m,idx in p.groupby('m').indices.items()}
            for j,t in enumerate(tests):
                out.append([kp,rate,*t,budget,*[err[best[m][j],j] for m in ['BA','EMA','IIR2']],*[best[m][j] for m in ['BA','EMA','IIR2']],*[x[best[m][j],j] for m in ['BA','EMA','IIR2']]])
        return out
    k,h,c=coeff(y0,y1,1)
    rows=opt(*coeff((1-q)**3*y0,(1-q)**3*y1,0))
    return rows
if __name__=='__main__':
 p,H=filters()
 rows=[]
 for kp,rate in product([.12,.24,.48,.72,.96],[12.,24.,44.,88.]):
    rows.extend(benchloop(p,H,kp,rate))
 df=pd.DataFrame(rows,columns=['kp','rate','hz','kind','AR','rms','Jbudget','BA','EMA','IIR2','iBA','iEMA','iIIR','kvBA','kvEMA','kvIIR'])
 df['gain']=100*(1-df.BA/df[['EMA','IIR2']].min(axis=1))
 df.to_csv('loop.csv',index=False)
 for d in [df,df.query('AR==0'),df.query('AR==0 and rms<=.1 and kind!="tone"')]:
    print(d.groupby('kp').gain.agg(['min','median','max']))
    print(d.loc[d.groupby('kind').gain.idxmax()].round(4).to_string(index=False))
