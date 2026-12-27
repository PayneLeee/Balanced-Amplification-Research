"""Frozen filters, finite-bin spike readout, shared I/O and Dev-only calibration."""
from pathlib import Path
import os,sys,json,hashlib,io
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
DT=.05;SUB=20;N=16;R0=10.;RMAX=100.;GAIN=3.0344818955335735
DIR=np.stack([np.cos(np.arange(N)*2*np.pi/N),np.sin(np.arange(N)*2*np.pi/N)],1);COS=DIR@DIR.T
MODELS=['BA','SNA','FNA','IIR2','IIR2_scaled','EMA','Raw'];MS=[1,2,5,10,25,'inf'];REGIMES=['clean','pixel24','shake020','mixed20'];TARGETS=[.5,1.5]
DEV=Path('/mnt/data/payne/ba_reversal/experiments/native_v2_1/20261207_2qAug8')
TEST=Path('/mnt/data/payne/ba_reversal/experiments/offline_confirm_v3/20261208_lyu0vdfk')
LOCKS=json.loads((ROOT/'locked_params_v2_1.json').read_text())['cross_regime']['models']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v)for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v)for v in x]
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(float,np.floating)):return float(x)if np.isfinite(x)else None
    return x
def save(p,x):
    p=Path(p);p=p if p.is_absolute()else ROOT/p
    assert p.resolve().is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def save_npz(path,**arrays):
    p=Path(path);p=p if p.is_absolute()else ROOT/p
    assert p.resolve().is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True)
    buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);p.write_bytes(buffer.getvalue())
def gain(m):return GAIN if m in ['BA','SNA','FNA','IIR2_scaled']else 1.
def params(m):return {}if m=='Raw'else LOCKS['IIR2'if m=='IIR2_scaled'else m]['params']
class FrozenFilter:
    """Same20 midpointRK2 substeps as frozen source; exposes16 channel activity."""
    def __init__(self,model):
        self.model=model;self.p=params(model);self.a=np.zeros(16);self.b=np.zeros(16);self.y=np.zeros(16);self.base_y=np.zeros(16)
        if model=='BA':p=self.p;self.we=p['J']/16*(1+p['kappa_E']*COS);self.wi=p['k']*p['J']/16*(1+p['kappa_I']*COS)
    def step(self,u):
        u=np.asarray(u,float);p=self.p;n='IIR2'if self.model=='IIR2_scaled'else self.model
        if n=='Raw':y=u.copy()
        elif n=='EMA':self.a=(1-p['alpha'])*self.a+p['alpha']*u;y=self.a.copy()
        else:
            def f(a,b):
                if n=='BA':
                    rec=self.we@a-self.wi@b
                    return(-a+np.maximum(rec+p['g_E']*u,0))/p['tau'],(-b+np.maximum(rec+p['g_I']*u,0))/p['tau']
                if n=='IIR2':return b,p['omega']**2*(u-a)-2*p['zeta']*p['omega']*b
                rec=(1-1/p['gain'])*(2/16*COS@a)if n=='SNA'else np.zeros(16)
                return(-a+rec+(u if n=='SNA'else p['gain']*u))/p['tau'],np.zeros(16)
            h=DT/SUB
            for _ in range(SUB):
                da,db=f(self.a,self.b);ma=self.a+.5*h*da;mb=self.b+.5*h*db;da,db=f(ma,mb);self.a+=h*da;self.b+=h*db
            y=self.a.copy()
        self.base_y=y.copy();self.y=y*GAIN if self.model=='IIR2_scaled'else y;return self.y.copy()
def batch_channels(U,m):
    sys.path.insert(0,str(ROOT/'frozen'))
    from models_v2_1 import simulate_grid
    source='IIR2'if m=='IIR2_scaled'else m
    y=simulate_grid(U,[params(m)],source,device='cpu')[0]
    return y*GAIN if m=='IIR2_scaled'else y
def rows(split,regime):
    root=DEV if split=='Dev'else TEST;ids=range(4)if split=='Dev'else range(20,32);out=[]
    for seed in ids:
        for speed in [.03,.09]:
            path=root/'cache'/regime/f's{seed:02d}_{speed:.2f}.npz'
            with np.load(path,allow_pickle=False)as z:u=np.asarray(z['U_mt'],float);xy=np.asarray(z['score_xy'],float)
            with np.load(root/'cache/clean'/path.name,allow_pickle=False)as z:axis=np.asarray(z['axis'],float)
            pp=xy@axis;sgn=np.sign(np.diff(pp,prepend=pp[0]));events=np.array([i for i in range(15,len(sgn)-12)if abs(sgn[i])==1 and np.all(sgn[i:i+4]==sgn[i])and np.all(sgn[i-4:i]==-sgn[i])],int)
            out.append(dict(init=seed,speed=speed,U=u,length=len(u),axis=axis,sign=sgn,events=events,path=str(path),sha256=sha(path)))
    return out
def pad(rr):
    u=np.zeros((len(rr),max(r['length']for r in rr),16))
    for i,r in enumerate(rr):u[i,:r['length']]=r['U']
    return u
def spike_rates(y,beta):return np.clip(R0+beta*np.maximum(y,0),0,RMAX)
def spike_readouts(y,beta,uniforms,ms=MS):
    rates=spike_rates(y,beta);prob=rates*(DT/SUB);assert np.max(prob)<=.25+1e-15
    hits=uniforms<prob[:,:,None,None];cum=hits.sum(3,dtype=np.int64).cumsum(2)
    expected=(rates-R0)@DIR/beta;out={};meta={}
    variance=(rates*(1-rates*(DT/SUB)))@((DIR*DIR))/((beta**2)*DT)
    for m in ms:
        if m=='inf':v=expected.copy();actual_rate=float(rates[15:].mean());total_spikes=None;sig=0.
        else:
            counts=cum[:,:,int(m)-1];v=(counts/(m*DT)-R0)@DIR/beta;actual_rate=float(counts[15:].mean()/(m*DT));total_spikes=int(counts[15:].sum());sig=float(np.sqrt(variance[15:].mean()/m))
        out[str(m)]=v;meta[str(m)]=dict(expected_mean_Hz=float(rates[15:].mean()),sample_mean_Hz=actual_rate,total_spikes=total_spikes,spike_saturation_rate=float(np.mean(rates[15:]>=RMAX-1e-12)),negative_channel_fraction=float(np.mean(y[15:]<0)),predicted_sigma_per_axis=sig,
            distortion_rmse_vs_unbounded_vector=float(np.sqrt(np.mean((expected[15:]-(y@DIR)[15:])**2))),count_law='Binomial(M*20,r*2.5ms);not exactPoisson or a membraneLIF model')
    return out,meta
def uniforms(split,seed,speed,T,maxM=25,domain=71):
    stream=np.random.default_rng(np.random.SeedSequence([20261209,domain,0 if split=='Dev'else 1,seed,0 if speed==.03 else 1]))
    return stream.random((T,16,maxM,20))
def canonical(v,row,hs):
    sys.path.insert(0,str(ROOT/'frozen'));from canonical_metrics import canonical_scores
    return canonical_scores(v,row,hs)
def calibrate(vs,rr,sigma):
    magnitudes=np.concatenate([np.linalg.norm(v[:r['length']][15:],axis=1)for v,r in zip(vs,rr)])
    hs=np.linspace(0,float(np.median(magnitudes)+6*sigma),40)
    ss=np.stack([canonical(v[:r['length']],r,hs)for v,r in zip(vs,rr)],1);tot=ss.sum(1)
    far=tot[:,4]*1200/tot[:,5];miss=tot[:,2]/tot[:,3];loss=(tot[:,0]+12*tot[:,2])/tot[:,3];res=np.divide(tot[:,6],tot[:,7],out=np.full(40,np.inf),where=tot[:,7]>0)
    rank=lambda j:(loss[j],res[j],far[j],hs[j]);points={}
    for target in TARGETS:
        feasible=np.flatnonzero((far<=target+1e-12)&(miss<=.5));ok=bool(len(feasible))
        if ok:j=int(min(feasible,key=rank))
        else:
            nondeg=np.flatnonzero(miss<=.5)
            j=int(min(nondeg,key=lambda j:(far[j],loss[j],res[j],hs[j])))if len(nondeg)else int(min(range(40),key=lambda j:(miss[j],far[j],loss[j],hs[j])))
        per={str(sp):ss[j,[i for i,r in enumerate(rr)if r['speed']==sp]].sum(0)for sp in [.03,.09]}
        points[str(target)]=dict(threshold=float(hs[j]),dev_attained=ok,dev_totals=tot[j],dev_per_speed=per,dev_any_speed_miss_above_half=any(x[2]/x[3]>.5 for x in per.values()))
    return dict(points=points,thresholds=hs,sigma_Dev_predicted=sigma,totals=tot)
