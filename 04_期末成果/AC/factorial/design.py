import json,itertools,sys
from pathlib import Path
import pandas as pd,numpy as np
from verify import ImageController
from velocity_feedforward import CameraPlaneMapper
B=np.loadtxt('plant.csv',delimiter=',')
base=json.load(open('reference.json'))['spec']
models=['BA','IIR2_scaled','EMA','FNA','SNA']
periods=[.5,1,2];rates=[20,10,5];caps=[20,15,25]
screen=[15,16,45,46]
def drive(p):
    rows=[]
    for seed in [10,11,12,13,40,41,42,43]:
        path=Path('runs',f'dev_{p}_20_0_BA_{seed}')
        d=json.load(open(path/'result.json'));s=d['spec'];c=d['camera']
        cam=CameraPlaneMapper(c['position'],c['rotation_camera_to_world'],c['fovy_degrees'])
        a=dict(np.load(path/'trajectory.npz'))
        centers=[cam.project(v+np.r_[s['bias_xy_m'],0]) for v in a['raw_position']]
        flows=[]
        for m in models:
            if m=='BA':ff=a['ff']
            else:
                ctrl=ImageController(m,s['condition'],seed,s['split'],1.4,4.2,d['z_hover'],cam,np.array([.05,.05]),.05,s['hardware'],s['bias_xy_m'])
                ctrl.stride=1;ctrl.offset=0
                ff=np.array([ctrl.step(i,u,dict(center_xy=centers[i],occluded=a['occluded'][i]),a['eef'][i])[1]['ff'] for i,u in enumerate(a['U'])])
            flows.append(ff*1000)
        rows.append([a[k]*1000 for k in ['target','eef','estimated_position']]+[np.asarray(flows),a['action'][:,:3]*50])
    return [np.array(v) for v in zip(*rows)]
def evaluate(inputs,mi,hz):
    p,e,x,vec,cmd=inputs
    n=len(p);N=e.shape[1]-1
    grid=np.array(list(itertools.product(np.arange(5,18)/10,np.arange(61)*.15)))
    g=len(grid);kp=grid[:,0,None,None];kv=grid[:,1,None,None]
    y=np.broadcast_to(e[:,30],(g,n,3)).copy()
    h=cmd[:,29]
    delta=e[:,30]-e[:,29]
    dist=np.zeros((g,n));j2=dist.copy()
    stride=20//hz;offset=np.arange(n)%stride;ids=np.arange(n)
    v=vec[:,mi]
    a=np.empty_like(y)
    for t in range(30,N):
        a[:,:,:2]=kp*(x[:,t-1,:2]-[100,0]-y[:,:,:2])+kv*v[ids,t-(t-30-offset)%stride]
        a[:,:,2]=159.182393777562-y[:,:,2];np.clip(a,-50,50,out=a)
        step=a@B[:3]+h@B[3:6]+delta@B[6:9]+B[9]
        y+=step
        if t>=39:dist+=np.sum((y[:,:,:2]-p[:,t+1,:2]+[100,0])**2,axis=2)
        if t>=42:j2+=np.sum((step-2*delta+prev)**2,axis=2)*64
        prev,delta=delta,step;h=a.copy()
    err=np.sqrt(dist/(N-39));jerk=np.sqrt(j2/(N-42))
    return grid,err,jerk
def plan():
    rows=[];all_dev=[]
    for p in periods:
        a=drive(p)
        for mi,m in enumerate(models):
            for hz in rates:
                grid,err,jerk=evaluate(a,mi,hz)
                avg=err.mean(1);j=jerk.mean(1)
                all_dev.extend([p,hz,m,*pair,l,r] for pair,l,r in zip(grid,avg,j))
                for cap in caps:
                    ids=np.flatnonzero(j<=cap*.90)
                    k=ids[avg[ids].argmin()]
                    rows.append([p,hz,cap,m,*grid[k],avg[k],j[k]])
        print('locked',p,flush=True)
    df=pd.DataFrame(rows,columns='period hz cap model kp kv dev_rmse dev_jerk'.split())
    df.to_csv('locks.csv',index=False)
    pd.DataFrame(all_dev,columns='period hz model kp kv rmse jerk'.split()).to_csv('grid.csv',index=False)
    return df
def jobs(df,group,seeds):
    batches=[[] for _ in range(12)]; seen={}
    for j,(p,d) in enumerate(df.groupby('period')):
        p=int(p) if p>=1 and p%1==0 else p
        for i,seed in enumerate(seeds):
            for r in d.itertuples():
                sig=(p,r.hz,seed,r.model,r.kp,r.kv)
                if sig in seen:
                    seen[sig]['caps'].append(r.cap)
                    continue
                t=dict(base,condition='Q3_Float64_Shake',init=seed,period=p,hz=r.hz,offset=i%(20//r.hz),caps=[r.cap],frames=200,model=r.model,Kp=r.kp,Kv=r.kv,key=f'{group}_{p}_{r.hz}_{r.cap}_{r.model}_{seed}')
                batches[(j*len(seeds)+i)%12].append(t)
                seen[sig]=t
    Path(group+'.json').write_text(json.dumps(batches,indent=1))
    print(group,len(seen),[len(x) for x in batches])
if __name__=='__main__':jobs(plan(),'screen',screen)
