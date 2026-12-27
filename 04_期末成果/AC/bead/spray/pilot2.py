from sense import *
from concurrent.futures import ProcessPoolExecutor
params=dict(BA16=[.02,.04,.072,.15,.3],BA4=[.02,.072,.15,.3,.6],EMA=[.03,.08,.16,.29,.55,.95],LP=[3.,5.,8.,12.,20.,40.],G_EMA=[.1,.29,.55,.95],Encoder=[1.],Contour=[.072],Pos=[1.])
def process(s):
 rows=[]
 for rpm in [20.,40.]:
    p=center_motion(s,'line',rpm=rpm,cam=True)
    for name,par in params.items():
        ZL=[1.,.45,2.] if name=='LP' else [1.]
        for b in par:
            for z in ZL:
                raw,sat=sense(p,name,b,z)
                for g in ([1.] if name in ('Pos','Encoder') else [.25,.5,.75,1.,1.25,1.5,2.]):
                    est=predict(p,g*raw);j=jerk(est*.001);er=est-p.c
                    for az in [0,np.pi/2]:
                        rel=local_hit(p,(est+AIM*rot(az))*.001)
                        H,w=coating(rel,10,56,20)
                        m=metrics(H,w)
                        rows.append(dict(seed=s,name=name,rpm=rpm,az=az,b=b,z=z,g=g,sat=sat,err=rms(er[START:]),j=j,**m))
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(4) as e:
    d=pd.DataFrame([r for u in e.map(process,range(10)) for r in u])
 a=d.groupby(['name','rpm','az','b','z','g']).mean(numeric_only=True).reset_index()
 print(a[a.j<7.5].sort_values('rmse').drop_duplicates(['rpm','az','name']).sort_values(['rpm','az','rmse'])[['rpm','az','name','b','z','g','sat','err','j','rmse','ok20']].round(3).to_string(index=False))
 d.to_csv('tmp/dev2.csv',index=False)
