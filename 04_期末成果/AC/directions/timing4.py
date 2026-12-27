"""Measure the additional four-direction baseline in a separate batch."""
from study import *
x=np.load('optical_flow.npz')['T-1-regular-BA'].astype(float)
v=encode(x,4);D=dirs(4);out=np.empty((len(v),2));d=np.zeros_like(out)
ms=[]
for j in range(16):
 tic=time.perf_counter_ns()
 for _ in range(4):lib.ring(4,len(v),.072,1e100,D,v,out,d)
 if j>0:ms.append(dict(N=4,trial=j,us_per_step=(time.perf_counter_ns()-tic)*.001/4/len(v)))
save('timing_four_dirs.csv',ms)
print(np.median([s['us_per_step'] for s in ms]))
