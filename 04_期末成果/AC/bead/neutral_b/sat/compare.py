from sat import *
def cases(mu,speed):
    assert mu<=speed
    return {
     'coherent': np.array([[mu,0.]]*12),
     'same_dir_outlier':np.array([[mu/4.,0.]]*11+[[9.25*mu,0.]]),
     'opposed':np.array([[(speed+mu)*.75,0.]]*8+[[-1.5*(speed-mu),0.]]*4),
     'single_opposed':np.array([[6*(speed+mu)/11.,0.]]*11+[[-6*(speed-mu),0.]]),
     'orthogonal':np.array([[3*mu,0.]]*4+[[0.,1.5*(speed-mu)]]*4+[[0.,-1.5*(speed-mu)]]*4),
     'dispersed':np.concatenate([np.array([[3*mu,0.]]*4),D[::2]*1.5*(speed-mu)]),
     'cross':np.array([[mu,np.sqrt(speed**2-mu**2)]]*6+[[mu,-np.sqrt(speed**2-mu**2)]]*6),
    }
def simulate(mu,speed,cap,tau,k,src=None):
    A=cases(mu,speed)
    c=A['coherent']
    rows=[]
    for key,q in A.items():
        base=np.repeat(c[None],18,0)
        chunk=np.repeat(q[None],k,0)
        u=encode(np.concatenate([base,chunk,base]))
        x,d=full(u,tau,cap)
        v=np.einsum('ti,ij->tj',u,D)/4
        y=red(v,tau);w=np.linalg.norm(q,axis=1)
        assert np.allclose(v,[mu,0])
        rows.append(dict(mu=mu,speed=speed,cap=cap,tau=tau,k=k,name=key,avg_abs=w.mean(),rms=np.mean(w**2)**.5,dc=u[18].mean(),pre=x[17,0],first=x[18,0],end=x[17+k,0],post1=x[18+k,0],post3=x[20+k,0],min_x=x[18:,0].min(),max_x=x[18:,0].max(),limited_last=d[17+k],off=y[17+k,0]))
    return rows
if __name__=='__main__':
    rows=[]
    for tau in [.060,.072]:
        for cap in [5.,10.,20.,1.e5]:
            for mu in [1.,2.,3.,4.,5.]:
                for speed in [mu,3.,4.,5.,6.,7.,8.,10.]:
                    if speed<mu:continue
                    for k in [1,2,4,18]:
                        rows+=simulate(mu,speed,cap,tau,k)
    d=pd.DataFrame(rows).drop_duplicates(); d.to_csv('shape.csv',index=False)
    q=d.query('cap==10 and tau==.072 and mu==2 and speed==6')
    print(q.query('k==18').round(4).to_string(index=False))
    print(q.query('name=="opposed" or name=="cross"').round(4).to_string(index=False))
    print(d.query('cap==10 and tau==.072 and mu==2 and k==18').pivot(index='speed',columns='name',values='end').round(3).to_string())
    print(d.query('cap==10 and tau==.072 and mu==speed and k==18 and name=="coherent"')[['mu','end']])
