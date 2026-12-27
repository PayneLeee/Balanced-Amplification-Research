"""Paired tolerance comparisons and trajectory checks."""
from analyze import *
z=pd.read_csv(root/'episodes.csv')
d=pd.DataFrame(map(score,sorted((root/'extra').glob('*.npz'))))
assert len(d)==1296 and set(d.control)=={'r12','r22','r25'}
d.to_csv(root/'tolerance.csv',index=False,float_format='%.9g')
f=z.query("control=='fixed' and delay<=200").assign(control='r18')
g=pd.concat([d,f],ignore_index=True)
h=g.pivot(index=['control','delay','seed'],columns='model',values='hit')
assert h.shape==(432,4) and not h.isna().any().any()
print(h.groupby(level=[0,1]).sum())
print('error at window opening in mm',g.groupby(['control','delay','model']).error_at_100ms_mm.median().unstack().round(2))
print('early',g.early_steps.max(),g.turn_ms.value_counts())
assert g.groupby(['seed','model','delay']).launch_err_mm.apply(np.ptp).max()<.0001
# First-contact robustness, and geometry validation for every recorded condition.
audit=[]
for path in sorted(list((root/'raw').glob('*.npz'))+list((root/'extra').glob('*.npz'))):
    variant,seed,model,k=path.stem.split('_')
    with np.load(path) as r:a=r['a'];b=r['b']
    radius={'fixed':18,'transfer':18,'r12':12,'r22':22,'r25':25}[variant]
    force=a[:,6]
    ok=(force>=.5)&(a[:,7]>=.8)&(a[:,2]>a[:,5])
    idx=np.flatnonzero(force>0)
    if len(idx):
        i=idx[0]
        dist=np.linalg.norm(a[i,:2]-a[i,3:5])*1000
        assert dist<radius+5+.01
        touch_ms=2*(i-25*(int(k)-48))
        first=int(100<=touch_ms<196 and ok[i:i+3].all())
    else:touch_ms=dist=np.nan;first=0
    audit.append([variant,int(seed),'BA' if model=='Linear' else model,(int(k)-50)*50,radius,first,touch_ms,dist])
audit=pd.DataFrame(audit,columns=['control','seed','model','delay','radius_mm','clean_first','first_ms','first_distance_mm'])
audit.to_csv(root/'audit.csv',index=False)
print(audit.groupby(['control','model']).clean_first.sum().unstack())
print(audit.groupby('control').first_ms.min())
print('verify',len(audit))
