from b import *
from paths_c import seeds
seed=seeds[int(sys.argv[1])]
run([dict(base,init=seed,key=f"M-{seed}-{r['model']}",condition=Q3,period=1,frames=200,hz=20,offset=0,controller='matched',Kp=float(r['Kp']),Kv=float(r['Kv']),model='IIR2_scaled' if r['model']=='IIR2' else r['model'])for r in csv.DictReader(open('M_lock.csv'))])
