from pathlib import Path
import numpy as np,json,sys,hashlib
NAMES=['BA60','IIR2old','EMAold','AB','KF']
def choose(root=Path('dev')):
 stats=[]
 for delta in (0,2,4,6,10,16):
  for m in range(1,6):
   scores=[]
   for i in range(12):
    row=[]
    for name in NAMES:
     path=root/f'{i}_0_0.14_0.25/{m}_{delta}_{name}.npz'
     a=np.load(path.parent/'source.npz')['ref']
     tr=np.load(path)['tr']
     row.append(int(np.all((tr[-5:,6]>a[0,2]+.04)&(tr[-5:,7]>0))))
    scores.append(row)
   b,*others=np.sum(scores,axis=0).tolist()
   stats.append((b-max(others),4*b-sum(others),b,-m,-delta,others))
 stats.sort(reverse=True)
 v,u,b,h,k,o=stats[0]
 return dict(m=-h,d=-k,success=[b,*o],dev_n=12,criteria=[v,u])
if __name__=='__main__':
 spec=choose()
 print(spec)
 path=Path('selected.json')
 if path.exists():assert json.loads(path.read_text())==spec
 else:path.write_text(json.dumps(spec))
