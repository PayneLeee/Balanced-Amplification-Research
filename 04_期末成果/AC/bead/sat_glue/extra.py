from held import *
GRID=[.5,1.,1.5,2.,2.5,3.,4.,5.,6.,8.,10.,12.,15.,20.,1.e100]
NEWTEST=range(7200,7232)
COND={'base':(1,30,1/3),'clean':(0,0,0),'half_rate':(.5,30,1/3),'double_rate':(2,30,1/3),
      'frac16':(1,30,1/6),'frac12':(1,30,1/2),**{f'amp{v}':(1,v,1/3) for v in [5,10,15,20,40]},'gain4':(0,0,0),'speed':(0,0,0)}
NAMES=['BA16','BA16_mean','BA4','BA4_pre','BA4_post','BA4_preDev','BA4_postDev','BA4_median','BA512','EMA','IIR2']
def clamp(x,threshold):
    return x*np.minimum(1.,threshold/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12))
@lru_cache(maxsize=6)
def frames(speed,s):
    b=board('speed' if speed else 'normal',s)
    cam=sensor.measure(b[::SUB],s,.2,return_frames=True)
    vec,raw=extract_flow(cam['frames'])
    assert np.array_equal(raw['U'],cam['U']) and np.array_equal(raw['pos'],cam['pos'])
    return b,cam['pos'],vec
def view(k,s):
    b,pos,orig=frames(k=='speed',s)
    vec=[z.copy() for z in orig]
    rate,amp,frac=COND[k];mult=4. if k=='gain4' else 1.
    counts=np.zeros(len(vec),int)
    if rate>0:
        r=np.random.default_rng([int(s),127374]);rr=np.random.default_rng([int(s),829303])
        for i,start in enumerate(range(0,len(vec)-1,20)):
            j=start+1+int(r.integers(0,20))
            idx=r.choice(len(vec[j]),size=int(np.rint(len(vec[j])/3)),replace=False)
            theta=r.uniform(-np.pi,np.pi)
            if rate==.5 and i%2==1:continue
            nx=int(np.rint(len(vec[j])*frac))
            if nx<len(idx):idx=idx[:nx]
            elif nx>len(idx):
                idx=np.r_[idx,rr.choice(np.setdiff1d(np.arange(len(vec[j])),idx),nx-len(idx),replace=False)]
            vec[j][idx]+=amp*np.array([np.cos(theta),np.sin(theta)])
            counts[j]=len(idx)
            if rate==2:
                l=start+1+(j-start-1+10)%20
                idx=rr.choice(len(vec[l]),size=int(np.rint(len(vec[l])*frac)),replace=False)
                theta=rr.uniform(-np.pi,np.pi)
                vec[l][idx]+=amp*np.array([np.cos(theta),np.sin(theta)])
                counts[l]=len(idx)
    mean=np.array([q.mean(0) for q in vec])*mult
    return b,pos,vec,mean,mult,counts
def physical(b,pos,v):
    r=control(pos,v[:,0]*sensor.MM_PER_PX*.001,1.,KP,24.,ref=b,lag=0)
    st=score(r,b)
    model=setup()[0];q=r['q'];tau=np.max(abs(r['tau'])/model.actuator_ctrlrange[:,1]);mar=np.minimum(q-model.jnt_range[:,0],model.jnt_range[:,1]-q).min()
    assert tau<1 and mar>0 and st['start']<400.05 and st['finish']>579.95
    return dict(**st,tau_ratio=tau,margin=mar)
def calibrate(s):
    b,pos,vec,mean,mult,counts=view('base',s)
    out=[]
    for level in GRID:
        for f,z in [('BA4_preDev',four(clamp(mean,level))),('BA4_postDev',clamp(four(mean),level))]:
            out.append(dict(seed=s,model=f,level=level,**physical(b,pos,z)))
    return out
def panel(k,s,limits):
    b,pos,vec,mean,mult,counts=view(k,s)
    u16=encode(vec,16)*mult;u512=encode(vec,512)*mult
    if k=='base':assert np.max(abs(scenario('local',s)[3]['U']-u16))<1e-10
    mean_u=np.maximum(np.einsum('ij,kj->ik',mean,D(16)),0.)
    assert np.max(abs(np.einsum('ij,jk->ik',u16,D(16))/4-mean))<1.e-10
    assert np.max(abs(np.einsum('ij,jk->ik',mean_u,D(16))/4-mean))<1.e-10
    y={}
    y['BA16'],d=ring(u16)
    y['BA16_mean'],du=ring(mean_u)
    y['BA512']=ring(u512)[0]
    y['BA4']=four(mean)
    y['BA4_pre']=four(clamp(mean,CLIP));y['BA4_post']=clamp(y['BA4'],CLIP)
    y['BA4_preDev']=four(clamp(mean,limits['BA4_preDev']));y['BA4_postDev']=clamp(y['BA4'],limits['BA4_postDev'])
    y['BA4_median']=four(np.stack([np.median(x,axis=0) for x in vec])*mult)
    for m in ('EMA','IIR2'):
        f=Filter(m,*P[m]);y[m]=np.array([f.step(z) for z in mean])
    assert set(NAMES)==set(y)
    common=dict(case=k,seed=s,rate=COND[k][0],amp=COND[k][1],frac=COND[k][2],actual_frac=np.mean([counts[j]/len(vec[j]) for j in np.flatnonzero(counts[20:-1])+20]) if counts.any() else 0.,
        n_fault_frames=int(np.sum(counts[20:-1]>0)),sat16_pct=np.mean(d[20:-1,1]>0)*100.,sat16_mean_pct=np.mean(du[20:-1,1]>0)*100.,
        diff16_mean_px=np.linalg.norm((y['BA16']-y['BA16_mean'])/mult,axis=1).max(),diff16_512_px=np.linalg.norm((y['BA16']-y['BA512'])/mult,axis=1).max())
    cache={};out=[]
    for m in NAMES:
        v=y[m]/mult
        key=v.tobytes()
        if key not in cache:cache[key]=physical(b,pos,v)
        out.append(dict(**common,model=m,**cache[key]))
    return out
def bundle(arg):
    s,limits=arg
    return [z for k in COND for z in panel(k,s,limits)]
if __name__=='__main__':
    Path('more').mkdir(exist_ok=True)
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        z=pd.DataFrame([a for rows in pool.map(calibrate,DEV) for a in rows])
        z.to_csv('more/development.csv',index=False)
        m=z.groupby(['model','level']).mean(numeric_only=True).reset_index()
        best=m.loc[m.groupby('model').rmse.idxmin()]
        print(best[['model','level','rmse','jerk500','cover']],flush=True)
        limits=best.set_index('model').level.to_dict()
        Path('more/limits.json').write_text(json.dumps(limits,indent=2))
        files=['extra.py','robustness.md','ring.c','sat.py','more/limits.json','../arm.py','../sensor.py','../bench.py','extract_flow.py']
        lock={f:hashfile(f) for f in files};Path('more/lock.json').write_text(json.dumps(lock,indent=2))
        rows=[]
        for i,r in enumerate(pool.map(bundle,[(s,limits) for s in NEWTEST])):
            rows.extend(r)
            if (i+1)%4==0:
                pd.DataFrame(rows).to_csv('more/rows.csv',index=False)
                print(i+1,perf_counter()-t,flush=True)
        assert all(hashfile(f)==h for f,h in lock.items())
        d=pd.DataFrame(rows)
        assert len(d)==32*len(COND)*len(NAMES)
        assert np.isfinite(d[['cover','rmse','jerk500']]).all().all()
        d.to_csv('more/rows.csv',index=False)
        print('completed',len(d))
