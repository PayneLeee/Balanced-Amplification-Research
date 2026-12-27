"""Second locked, independent synthetic cohort with additional mechanism controls."""
from run import *
from extra import discounted,axis_bank
from stats import check
import hashlib
from pathlib import Path
P=Path('data')
# Re-evaluate the IIR boundary without access to verification examples.
def wider():
 import calibrate as cal
 cal.models=['IIR2'];cal.scenes=['index']
 def extra(m):
    return [(x,z,10.) for x in np.geomspace(2,110,81) for z in [.04,.08,.12,.16,.2,.25,.3,.35,.4,.425,.45,.475,.5,.55,.6,.7,.85,1.,1.25,1.5,2.,2.8,3.5] if x*z<275]
 cal.trials=extra
 d=pd.DataFrame([r for s in DEV for r in cal.per(s)],columns=['seed','kind','model','b','z','cap','e2','e1','e0','j2','j1','j0'])
 a=cal.select(d)
 return a.loc[a.rule=='tuned'].iloc[0]
def lock():
 check()
 g=grids()['index','tuned']
 out={k:list(g[k][1:]) for k in ['BA16','EMA','IIR2','BA4','VarGate','Rigid','Dpos','Energy','Clip']}
 a=wider()
 out['IIRwide']=[float(a.b),float(a.z),10.,float(a.gain)]
 for r in pd.read_csv('data/extra_lock.csv').itertuples():
    if r.model not in out:
        out[r.model]=[r.b,r.damping,r.gate if r.gate else r.cap,r.gain]
 cfg=dict(models=out,seeds=[9000,9064],method='Paired 95% trial bootstrap, exploratory. Same cohort definition and control as main. Rotate the nonnegative excess (direction profile minus profile of the mean) by 90 degrees, preserving vector and channel sum. Intervene on the upper cap in a 2 x 2 interaction. Also remove directional structure of excess or remove excess entirely. No test fitting.',verify=hashlib.sha256(Path('verify.py').read_bytes()).hexdigest())
 (P/'verify_lock.json').write_text(json.dumps(cfg,indent=2))
 return cfg
def one(seed):
 cfg=json.load(open('data/verify_lock.json'))['models']
 d=get_scene(seed,'index');c,a,l,o,p,v,sc=d;x=prep(d)
 yy={};rr=[];pred={}
 for n,(tt,z,k,w) in cfg.items():
    if n in ['VarEMA','VarIIR2']:
        q=discounted(x,k)
        y=ema(q,tt) if n=='VarEMA' else biquad(q,iir_map(tt,z))
    elif n in ['Axis10','AxisTune']:y=axis_bank(x['mean'],[(tt,k)])[0]
    else:y=est(x,{'IIRwide':'IIR2'}.get(n,n),tt,z,k)[0]
    yy[n]=(w,y)
 T,_,K,W=cfg['BA16']
 yy['linear']=(W,four(x['mean'],T))
 U=x['U'];swapped=x['single']+np.roll(U-x['single'],4,axis=1)
 assert np.min(swapped)>-1e-10 and np.allclose(U.sum(1),swapped.sum(1)) and np.allclose(U@directions(16),swapped@directions(16))
 for key,Z in [('raw',U),('rot',swapped),('sum',x['iso']),('avg',x['single'])]:
    for ab,cap in [('On',K),('Off',1e9)]:yy[key+ab]=(W,full(Z,T,cap)[0])
 out={}
 for n,(w,y) in yy.items():
    tip,force=simulate(c,a,p,y,w)
    assert np.max(abs(basis(.48*p+w*y,p[0])-tip))<1e-7
    pred[n]=tip
    out[n]=dict(seed=seed,method=n,**score(c,tip))
 for n,z in out.items():
    ref='rawOff' if n.endswith('Off') or n=='linear' else 'rawOn'
    z['path_delta']=rms((pred[n]-pred[ref])[500:-1])
 return list(out.values())
def evaluate():
 cfg=json.load(open('data/verify_lock.json'));assert hashlib.sha256(Path('verify.py').read_bytes()).hexdigest()==cfg['verify']
 with ProcessPoolExecutor(max_workers=5) as ex:
    df=pd.DataFrame([r for a in ex.map(one,range(*cfg['seeds'])) for r in a])
 df.to_csv(P/'verify_test.csv',index=False)
 assert np.allclose(df.query('method=="rawOn"').rmse,df.query('method=="BA16"').rmse)
 q=df.groupby('method').mean(numeric_only=True)
 q.to_csv(P/'verify_mean.csv');print(q[['rmse','jerk500','in2','path_delta']].round(6).to_string())
 g=np.random.default_rng(6854).integers(0,64,(20000,64));rows=[]
 for m in ['rmse','jerk500','jerk20','in2']:
    p=df.pivot(index='seed',columns='method',values=m)
    delta={n:p[n]-p['BA16'] for n in p.columns if n!='BA16'}
    for n in ['avg','rot','sum']:
        delta[n+'_interaction']=(p[n+'On']-p.rawOn)-(p[n+'Off']-p.rawOff)
    for n,x in delta.items():
        v=x.to_numpy()
        lo,hi=np.percentile(v[g].mean(axis=1),[2.5,97.5]);rows.append(dict(versus=n,metric=m,other_minus_BA16=v.mean(),lo=lo,hi=hi,nneg=(v< -1e-7).sum(),npos=(v>1e-7).sum()))
 pd.DataFrame(rows).to_csv(P/'verify_delta.csv',index=False)
if __name__=='__main__':lock();evaluate()
