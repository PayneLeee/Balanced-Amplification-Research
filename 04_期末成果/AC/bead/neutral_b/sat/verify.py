from compare import *
def direct(u,tau,cap):
    n=16;R=8/n*(1+.8*np.einsum('ij,kj->ik',D,D))
    e=np.zeros(16);i=e.copy();x=[]
    for v in u:
        def f(a,b):
            r=R@(a-1.05*b)
            return np.clip(r+v,0,cap)-a,np.clip(r+.25*v,0,cap)-b
        h=.05/20/tau
        for _ in range(20):
            k1,k2=f(e,i);k1,k2=f(e+k1*h*.5,i+k2*h*.5)
            e+=h*k1;i+=h*k2
        x.append(e@D/(4*3.0344818955335735))
    return np.array(x)
def sweep():
 rows=[]; errors=[]
 for a in np.arange(0,22.5,.5):
    phi=a*np.pi/180
    R=np.array([[np.cos(phi),np.sin(phi)],[-np.sin(phi),np.cos(phi)]])
    allp=cases(2.,6.)
    c=allp['coherent']@R
    for k,v in allp.items():
        lines=np.concatenate([np.repeat(c[None],18,axis=0),np.repeat((v@R)[None],18,axis=0),np.repeat(c[None],18,axis=0)])
        U=encode(lines)
        u=U[18]
        assert np.allclose(u@D/4,c[0])
        for cap in (5.,10.,20.,1.e5):
            for t in (.06,.072):
                z,d=full(U,t,cap)
                if cap==10 and t==.072 and a in [0,5.5,11]:
                    errors.append(np.linalg.norm(direct(U,t,cap)-z,axis=-1).max())
                ez=z@R.T
                rows.append(dict(angle=a,cap=cap,tau=t,name=k,dc=u.mean(),x1=ez[18,0],x4=ez[21,0],x18=ez[35,0],y18=ez[35,1],recovery1=ez[36,0],sat_rate=d[35]))
 out=pd.DataFrame(rows)
 out.to_csv('rotation.csv',index=False)
 print('max |direct - code|',max(errors))
 for key in ('x18','dc'):
    z=out.query('tau==.072 and cap==10').pivot(index='angle',columns='name',values=key)
    print(key,z.agg(['mean','min','max']).T.round(5).to_string());print('opposed-orthogonal',min(z.opposed-z.orthogonal),max(z.opposed-z.orthogonal))
if __name__=='__main__':sweep()
