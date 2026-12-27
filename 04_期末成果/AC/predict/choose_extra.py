from pick_grid import *
def extra():
 stats=[]
 for speed in [.09,.14]:
  for d in [0,2,4,6,10]:
   for m in [1,3,5]:
    scores=[]
    for i in range(6):
     row=[]
     for name in NAMES:
      path=Path('extra')/f'{i}_0_{speed}_0.25/{m}_{d}_{name}_0.048_1.6_10.npz'
      ref=np.load(path.parent/'source.npz')['ref']
      tr=np.load(path)['tr']
      row.append(int(np.all((tr[-5:,6]>ref[0,2]+.04)&(tr[-5:,7]>0))))
     scores.append(row)
    b,*o=np.sum(scores,axis=0).tolist()
    stats.append((b-max(o),4*b-sum(o),b,-m,-d,-speed,o))
 v,u,b,h,k,s,o=max(stats)
 return dict(m=-h,d=-k,speed=-s,success=[b,*o],dev_n=6,criteria=[v,u])
if __name__=='__main__':
 s=extra();print(s)
 p=Path('secondary.json')
 if p.exists():assert json.loads(p.read_text())==s
 else:p.write_text(json.dumps(s))
