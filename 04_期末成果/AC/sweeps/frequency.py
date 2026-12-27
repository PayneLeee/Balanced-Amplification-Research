"""Fixed-speed virtual planar motion, empirical visual input templates. No new images."""
from plant import *
import sys
sys.path.insert(0,str(src))
from common7 import FrozenFilter,gain,DIR
B=fit()
def channel(U,model):
 # vectorize across sequences, same 20 substeps and parameters as the frozen filter
 f=FrozenFilter(model);p=f.p;h=.05/20
 a=np.zeros((len(U),16));b=a.copy();Y=np.empty_like(U,dtype=float)
 if model=='BA':
  def rhs(x,z,u):
   rec=x@f.we.T-z@f.wi.T
   return (-x+np.maximum(rec+p['g_E']*u,0))/p['tau'],(-z+np.maximum(rec+p['g_I']*u,0))/p['tau']
 elif model=='IIR2_scaled':
  def rhs(x,z,u):return z,p['omega']**2*(u-x)-2*p['zeta']*p['omega']*z
 elif model=='SNA':
  def rhs(x,z,u):return ((1-1/p['gain'])*.125*(x@(DIR@DIR.T))+u-x)/p['tau'],z*0
 elif model=='FNA':
  def rhs(x,z,u):return (p['gain']*u-x)/p['tau'],z*0
 for t in range(U.shape[1]):
  u=U[:,t]
  if model=='EMA':a=(1-p['alpha'])*a+p['alpha']*u
  else:
   for _ in range(20):
    da,db=rhs(a,b,u);da,db=rhs(a+(.5*h)*da,b+(.5*h)*db,u)
    a+=h*da;b+=h*db
  Y[:,t]=a*gain(model) if model=='IIR2_scaled' else a
 return Y
def camera_delta(xy,flow,cam):
 rot=np.array(cam['rotation_camera_to_world']);c=np.array(cam['position'])
 v=(xy-c)@rot
 q=v/(-v[...,2:]);q[...,:2]+=flow*np.array([1,-1])*2*np.tan(np.deg2rad(cam['fovy_degrees']/2))/127
 d=q@rot.T
 return 1000*(c+d*((cam['plane_z']-c[2])/d[...,2:])-xy)[...,:2]
def source(reg):
 paths=[runs/f'T_{reg}_BA_s{s}' for s in SEEDS]
 j=json.loads((paths[0]/'result.json').read_text())
 keys=['U','target','estimated_position','raw_position','Y','ff','jump_rejected']
 arrays=[]
 for p in paths:
  with np.load(p/'trajectory.npz')as x:
   arrays.append([x[k] for k in keys])
 return j,[np.stack(a)for a in zip(*arrays)]
def decode(Y,m,xyz,j,kind):
 if kind==2:
  h=j['spec']['hardware'];beta=h['beta_servo']
  rate=np.clip(10+beta*np.maximum(Y,0),0,100)
  samples=np.random.default_rng(815).binomial(40,rate*.0025)
  flow=((samples*10.-10.)@DIR)/(4*beta*gain(m))
 else: flow=(Y@DIR)/(4*gain(m))
 ff=camera_delta(xyz,flow,j['camera'])
 ff*=np.minimum(1.,20/np.maximum(1.e-12,np.linalg.norm(ff,axis=-1,keepdims=True)))
 return ff
def templates(data,L,variant):
 # t = 0 is first frame after a reversal. Reuse measured input/residual at
 # matched direction; repeat/truncate only the mid-stroke region.
 U,p,x,raw=data[:4];n=len(SEEDS)
 N=640;warm=80
 coord=np.arange(-warm,N+1);age=coord%L;side=coord//L
 # avoid incomplete final half-stroke, cycle over the first four complete ones
 first=rev[side%4];length=np.array([31,31,31,30])[side%4]
 sample=first+np.where(age<5,age,np.where(age>=L-5,length-(L-age),5+(age-5)%(length-10)))
 if variant=='alternate':
  sample=first+np.where(age<3,age,3+(age-3)%(length-3))
 sample=sample[:-1]
 unit=p[:,34,:2]-p[:,6,:2];unit/=np.linalg.norm(unit,axis=1,keepdims=True)
 s=(L/2-1-age)*np.where(side%2, -1,1)*7.
 goal=np.zeros((n,len(coord),3));goal[:,:,:2]=500*(p[:,34:35,:2]+p[:,65:66,:2])+unit[:,None,:]*s[None,:,None];goal[:,:,2]=39.18
 est=goal[:,:-1]+1000*(x[:,sample]-p[:,sample])
 y=goal.copy();y[:,:,0]-=100;y[:,:,2]=159.182393777562
 cmd=np.zeros((n,len(sample),3))
 return U[:,sample],raw[:,sample]+np.array([-.01413053734469533,.003415761407548998,0]),[goal,y,est,None,cmd],data[6][:,sample]
if __name__=='__main__':
 rows=[]
 for kind in (0,1,2):
  j,data=source(regimes[kind])
  # Verify implementation against recorded channels on the original inputs.
  for m in models:
   for i,s in enumerate(SEEDS[:2]):
    with np.load(runs/f'T_{regimes[kind]}_{m}_s{s}/trajectory.npz') as a:
     Y=channel(a["U"][None],m)
     np.testing.assert_allclose(Y[0],a['Y'],atol=1e-8)
     if kind!=2:
      xyz=a["raw_position"]+np.r_[j['spec']['bias_xy_m'],0]
      np.testing.assert_allclose(decode(Y[0],m,xyz,j,kind)*(~a['jump_rejected'])[:,None],a['ff']*1000,atol=1e-7)
  print('verified',kind,flush=True)
  for variant in ['primary','alternate']:
   series=[templates(data,L,variant)for L in (80,40,20,10)]
   U=np.concatenate([s[0]for s in series]);raw=np.concatenate([s[1]for s in series])
   for m in models:
    ff=decode(channel(U,m),m,raw,j,kind)
    for batch_id,L in enumerate((80,40,20,10)):
     inp=series[batch_id][2];inp[3]=ff[batch_id*20:(batch_id+1)*20]*(~series[batch_id][3])[:,:,None]
     if variant=="primary":
      (out/"drive").mkdir(exist_ok=True)
      np.savez(out/"drive"/f"{kind}_{L}_{m}.npz",**{f"x{idx}":value for idx,value in enumerate(inp)})
     y,c=simulate(B,inp,warm=30)
     scores=metrics(y,inp[0],rs=np.arange(80,720,L),warm=80)
     for s,vals,clip in zip(SEEDS,scores,c):rows.append([regimes[kind],variant,m,s,L*.05,*vals,clip])
   print(variant,kind,flush=True)
 df=pd.DataFrame(rows,columns='regime variant model seed interval rmse post jerk clip'.split())
 df.to_csv(out/'frequency.csv',index=False)
 df.groupby(['regime','variant','interval','model'])[['rmse','post','jerk','clip']].mean().to_csv(out/'frequency_mean.csv')
