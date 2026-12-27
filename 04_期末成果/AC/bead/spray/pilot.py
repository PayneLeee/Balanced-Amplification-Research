from sense import *
from concurrent.futures import ProcessPoolExecutor
names=['Pos','Encoder','BA4','BA16','EMA','LP','G_EMA','Contour','Rigid','F_BA16','F_BA4']
def dev(s):
 rows=[]
 for mode in ['line','index','continuous']:
    p=center_motion(s,mode)
    for name in names:rows.append(sim(p,name))
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(5) as e:
    d=pd.DataFrame([r for u in e.map(dev,range(12)) for r in u])
 print(d.groupby(['scene','name'])[['rmse','ok20','eff','jerk','track','sat']].mean().round(3))
 d.to_csv('tmp/pilot.csv',index=False)
