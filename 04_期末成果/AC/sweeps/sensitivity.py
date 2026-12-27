from frequency import source,templates,channel,decode
from cross import *
# Sensitivity after selecting two favorable cells. Compare different input stitching
# and a denser feedback grid. For each cell keep the common budget fixed.
table=[]
for kind,L,cap in [(0,20,12),(1,40,20)]:
 j,data=source(regimes[kind])
 for variant in ['primary','alternate']:
  u,raw,source_inputs,reject=templates(data,L,variant)
  for m in models:
   av=source_inputs.copy()
   av[3]=decode(channel(u,m),m,raw,j,kind)*(~reject[:,:,None])
   def sub(ss):return [v[[SEEDS.index(i) for i in ss]] for v in av]
   grid=list(itertools.product(np.round(np.arange(.5,1.71,.1),2),np.arange(61)*.15))
   a=sub(tune)
   values=np.concatenate([compare(a,L,grid[i:i+100]).mean(1)for i in range(0,len(grid),100)])
   for margin in [0,.05]:
    ids=np.where(values[:,2]<=cap*(1-margin))[0]
    best=ids[values[ids,0].argmin()]
    z=compare(sub(test),L,[grid[best]])[0].mean(0)
    table.append([kind,L,cap,variant,m,margin,*grid[best],values[best,2],*z,z[2]<=cap])
print('completed')
pd.DataFrame(table,columns='kind L budget variant model margin kp kv devjerk rmse post jerk clip feasible'.split()).to_csv(out/'sensitivity.csv',index=False)
