"""Post-hoc diagnostic. Never writes in results/. Run as python3 -m mechanism.probe from spray."""
from confirm import *
import time
M=Path('mechanism')
parts=range(19200,19296)
def sample_job(seed):
    v=job(seed,'line',20,'sector')
    v.aim=AIM*rot(np.pi/2)
    return v
def signals(p):
    w=p.flow.mean(1)
    u=encode(p.flow,16)
    single=encode(w[:,None],16)
    delta=(u-single).mean(1,keepdims=True)
    return w,u,single,delta
def train_one(seed):
    v=sample_job(seed)
    ps=params('BA16')+[(t,0.,0.) for t in [.65,.7,.8,.9,1.,1.2,1.5,1.8,2.,2.5,3.,4.]]
    g=pd.concat([gridrow(v,m,ps,gains=np.arange(41)*.05,azs=[90.]) for m in ('BA16','BA4','Energy','MeanSat','Open','Pos')])
    g['mode']='line';g['plugin']='sector';g['rpm']=20;g['scale']=1.
    return g,signals(v)[3]
def devfit(ex):
    gs,ds=zip(*ex.map(train_one,range(16)))
    best=choose(pd.concat(gs))
    best.to_csv(M/'dev_params.csv',index=False)
    print(best[['name','b','gain','rms','jerk']].to_string(index=False),flush=True)
    arr=best.set_index('name')[['b','gain']].T.to_dict('list')
    check=pd.read_csv('results/expanded_lock.csv').set_index('name')
    for n in ('BA4','BA16'):assert np.allclose(arr[n],check.loc[n,['b','gain']].astype(float))
    avg=np.mean(ds,axis=0)
    np.savetxt(M/'dev_extra.csv',avg,header='mean_added_drive_per_direction',comments='')
    return arr,avg
def states(z,t,cap=10):
    h,d=full(z,t,cap)
    return h, (d[24:84,1]>0).mean()*100
def trial(arg):
    seed,params0,dev=arg
    p=sample_job(seed)
    w,u,single,delta=signals(p)
    ba,sa=states(u,.6)
    op,so=states(u,.6,1.e9)
    low=four(w,.6)
    wt,sg=states(single,.6)
    et,se=states(single+delta,.6)
    dt,sd=states(single+dev,.6)
    cases={'BA16':(ba,1.3,sa),'BA4_tied':(low,1.3,0.),'Open':(op,1.3,so),'MeanSat':(wt,1.3,sg),'Energy':(et,1.3,se),'DevExtra':(dt,1.3,sd)}
    for n in ['BA4','MeanSat','Energy','Open']:
        tau,gain=params0[n]
        a,s=sense(p,n,tau=tau)
        cases[n+'_tuned']=(a,gain,s)
    t4,g4=params0['BA4']
    a,s=states(u,t4)
    cases['BA16_at_four']=(a,g4,s)
    # Keep all direction-encoding information, intermediate states and limits.
    from mechanism.reduced import reduced
    slim=reduced(u,tau=.6,cap=10.)
    cases['reduced']=(slim,1.3,sa)
    diff=dict(seed=seed,four_open=np.max(np.abs(low-op)),small_full=np.max(np.abs(slim-ba)),four_full=np.max(np.abs(low-ba)),energy_full=np.max(np.abs(et-ba)))
    assert diff['small_full']<1.e-10 and diff['four_open']<1.e-10,diff
    ref=np.diff(p.c[::25],axis=0,prepend=p.c[0:1])
    # One full turn in 60 camera samples or 1500 dynamics samples.
    def amp(x):return 2*abs(np.fft.rfft(x)[1])/len(x)
    sl=slice(24,84)
    rows=[];book={};trace={'t':np.arange(60)*.05,'mean_x':w[sl,0],'mean_y':w[sl,1],'center_y':ref[sl,1],'total':u[sl].sum(1),'excess':delta[sl,0]}
    for n,(sig,gain,sat) in cases.items():
        cmd=sig*gain
        key=cmd.tobytes()
        if key not in book:book[key]=dynamics(p,cmd)
        r=book[key];out=evaluate(p,r)
        err=(cmd-ref)[sl]
        devxy=(r['hit']*1e3-p.c)[START:-1]
        rad=np.linalg.norm(devxy,axis=1)-AIM
        assert np.isclose(np.mean(rad**2),out['radial']**2)
        dc=rad.mean();wave=amp(rad)
        row=dict(seed=seed,name=n,**out,sat=sat,y_bias=err[:,1].mean(),y_osc=amp(err[:,1]),y_std=err[:,1].std(),
                 uncomp_rms=rms(err),rad_bias=dc,rad_abs_bias=abs(dc),rad_std=rad.std(),rad_osc=wave,
                 rad_mse=(rad**2).mean(),rad_bias2=dc**2,rad_wave_ms=wave**2/2,rad_rest_ms=rad.var()-wave**2/2)
        rows.append(row)
        trace[n+'_r']=rad[::25]
        trace[n+'_dy']=cmd[sl,1]
    df=pd.DataFrame(trace);df['seed']=seed
    return rows,diff,df
def compare_pairs(d):
    out=[]
    for name,other in [('BA16','BA4_tuned'),('BA16','BA4_tied'),('BA16','Open'),('BA16','MeanSat'),('BA16','Energy'),('BA16','Energy_tuned'),('BA16','MeanSat_tuned'),('BA16','DevExtra'),('BA16_at_four','BA4_tuned'),('reduced','BA16'),('BA4_tied','Open'),('BA4_tuned','Open_tuned')]:
        x=d[d.name==name].set_index('seed')
        y=d[d.name==other].set_index('seed')
        for metric in ['rmse','ok20','radial','rad_osc','rad_std','rad_abs_bias','rad_mse','rad_wave_ms','rad_bias2','rad_rest_ms','jerk']:
            diff=(x[metric]-y[metric]).values
            idx=np.random.default_rng(857).integers(len(x),size=(20000,len(x)))
            lo,hi=np.percentile(diff[idx].mean(1),[2.5,97.5])
            out.append(dict(first=name,second=other,metric=metric,difference=diff.mean(),lo=lo,hi=hi,lower=(diff < -1.e-8).sum()))
    a=pd.DataFrame(out)
    a.to_csv(M/'contrasts.csv',index=False)
    print(a.query('metric=="rmse"').round(6).to_string(index=False))
def run():
    t=time.time()
    with ProcessPoolExecutor(5) as ex:
        args=devfit(ex)
        result=list(ex.map(trial,[(s,*args) for s in parts]))
    df=pd.DataFrame([r for b,_,_ in result for r in b])
    assert df.groupby('name').size().eq(96).all()
    orig=pd.read_csv('results/replicate.csv').query('pattern=="cluster"').set_index(['name','seed'])
    for name in ['BA16','BA4_tuned','Open','MeanSat','Energy']:
        x=df[df.name==name].set_index('seed').sort_index()
        cols=['rmse','radial','jerk','ok20']
        np.testing.assert_allclose(x[cols],orig.loc[name.removesuffix('_tuned')].sort_index()[cols],atol=1.e-9)
    df.to_csv(M/'pieces.csv',index=False)
    dif=pd.DataFrame([r for _,r,_ in result])
    dif.to_csv(M/'equivalence.csv',index=False)
    print(dif.max(),flush=True)
    pd.concat([r for _,_,r in result]).to_csv(M/'traces.csv.gz',index=False)
    av=df.groupby('name').mean().drop(columns='seed')
    av.to_csv(M/'averages.csv')
    print(av[['rmse','ok20','jerk','radial','sat','y_bias','y_osc','rad_bias','rad_abs_bias','rad_osc','rad_mse','rad_bias2','rad_wave_ms','rad_rest_ms']].round(5).to_string(),flush=True)
    compare_pairs(df)
    print('elapsed',time.time()-t)
if __name__=='__main__':run()
