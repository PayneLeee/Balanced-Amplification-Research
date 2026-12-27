"""Direction-count ablation. Run with Python 3.10+ / NumPy and a C compiler."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']: os.environ[name]='1'
from pathlib import Path
import subprocess,sys,ctypes as c,csv,json,hashlib,time,platform
import numpy as np
here=Path(__file__).resolve().parent
os.chdir(here);res=Path('results');res.mkdir(exist_ok=True)
flags=['cc','-O3','-std=c11','-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared','ring.c','-o',str(res/'ring.so')]
subprocess.run(flags,check=True)
lib=c.CDLL(str((res/'ring.so').resolve()))
P=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.ring.argtypes=[c.c_int,c.c_int,c.c_double,c.c_double,P,P,P,P];lib.four.argtypes=[c.c_int,c.c_double,P,P]
lib.ring.restype=lib.four.restype=None
ns=[8,16,32,64,128,256,512];taus=[.072,.060];G=3.0344818955335735
p=json.load(open('locked_params_v2_1.json'))['cross_regime']['models']['BA']['params']
assert p==dict(tau=.06,J=8.,k=1.05,kappa_I=.8,kappa_E=.8,g_E=1.,g_I=.25)
assert json.load(open('params.json'))['BA'][0]==taus[0]
def save(name,rows):
 with (res/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dirs(n):
 t=np.arange(n)*2*np.pi/n
 return np.stack([np.cos(t),np.sin(t)],1)
def full(u,tau,cap=1e100):
 l,n=u.shape; assert n in [4]+ns
 x=np.empty((l,2)); d=np.zeros_like(x)
 lib.ring(n,l,tau,cap,dirs(n),np.ascontiguousarray(u),x,d)
 return x,d
def reduced(v,tau):
 out=np.empty_like(v,order='C');lib.four(len(v),tau,np.ascontiguousarray(v),out);return out
def direct(u,tau,cap=1e100):
 # Unfactorized reference. Both full NxN matrices are applied at every RK2 stage.
 n=u.shape[1];D=dirs(n);W=8/n*(1+.8*(np.einsum('ij,kj->ik',D,D)));Z=1.05*W
 a=np.zeros(n);b=a.copy();out=[];h=.05/20/tau
 def fun(a,b,x):
    r=np.einsum('ij,j->i',W,a)-np.einsum('ij,j->i',Z,b)
    return np.clip(r+x,0,cap)-a,np.clip(r+.25*x,0,cap)-b
 for v in u:
    for _ in range(20):
        aa,bb=fun(a,b,v)
        aa,bb=fun(a+h*.5*aa,b+h*.5*bb,v)
        a+=h*aa;b+=h*bb
    out.append(np.einsum('i,ij->j',a,D)*(4/n/G))
 return np.stack(out)
def norm(x):return np.linalg.norm(x,axis=-1)
def encode(v,n):
 D=dirs(n);return np.concatenate([np.maximum(np.einsum('tpa,na->tpn',v[s:s+16],D),0.).mean(1) for s in range(0,len(v),16)])
def row(name,tau,n,a,b,d,ref):
 e=norm(a-b)
 return dict(clip=name,tau_ms=int(round(tau*1000)),N=n,frames=len(e),max_xy_px=float(e.max()),rms_xy_px=float(np.mean(e**2)**.5),max_vs_512_px=norm(a-ref).max(),above_1e10=int((e>1e-10).sum()),negatives=int(d[:,0].sum()),saturations=int(d[:,1].sum()),nonlinear_frames=int(np.any(d>0,axis=1).sum()))
def summary(rows):
 s=[]
 for tau,n in sorted(set((r['tau_ms'],r['N']) for r in rows)):
    q=[r for r in rows if (r['tau_ms'],r['N'])==(tau,n)]
    tot=lambda x:sum(r[x] for r in q)
    s.append(dict(tau_ms=tau,N=n,states=2*n,clips=len(q),frames=tot('frames'),max_xy_px=max(r['max_xy_px'] for r in q),rms_xy_px=(sum(r['rms_xy_px']**2*r['frames'] for r in q)/tot('frames'))**.5,max_vs_512_px=max(r['max_vs_512_px'] for r in q),above_1e10=tot('above_1e10'),negatives=tot('negatives'),saturations=tot('saturations'),nonlinear_frames=tot('nonlinear_frames')))
 return s
def main():
 raw=np.load('optical_flow.npz')
 samples=[];records=[];stress=[];checks=[];archive=[];timed={}
 for key in raw.files:
    flow=raw[key].astype(float);mean=flow.mean(1)
    inputs={n:encode(flow,n) for n in ns}
    if key=='T-1-regular-BA':timed=inputs.copy();timed[0]=mean
    for tau in taus:
        y=reduced(mean,tau);ref=full(inputs[512],tau)[0]
        for n,u in inputs.items():
            z,d=full(u,tau)
            r=row(key,tau,n,z,y,d,ref)
            r['input_residual_px']=norm((np.einsum('tn,nk->tk',u,dirs(n)))*(4/n)-mean).max()
            records.append(r)
            for j in range(len(z)):
                samples.append(dict(clip=key,tau_ms=round(tau*1000),N=n,frame=j+1,dx=mean[j,0],dy=mean[j,1],ring_x=z[j,0],ring_y=z[j,1],four_x=y[j,0],four_y=y[j,1],diff=norm(y[j]-z[j]),neg=int(d[j,0])))
            if key=='T-1-regular-BA' and tau==.072:
                checks.append(dict(N=n,max_direct=norm(direct(u,tau)-z).max()))
            if tau==.072:
                c,l=full(u,tau,10.);stress.append(row(key,tau,n,c,y,l,full(inputs[512],tau,10.)[0]))
 print('video',summary(records)[-1],flush=True)
 save('frames.csv',samples);save('per_clip.csv',records);save('directions.csv',summary(records));save('cap10.csv',summary(stress));save('dense_check.csv',checks)
 assert max(v['max_direct'] for v in checks)<1e-10
 ref={name:sha for sha,name in (x.split('  ',1) for x in Path('SHA256SUMS').read_text().splitlines())}
 for f in sorted(Path('input').glob('Test_*.npz')):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==ref[str(f)]
    u=np.load(f)['U'];v=np.einsum('tn,nk->tk',u,dirs(16))/4
    for t in taus:
        a,d=full(u,t);b=reduced(v,t)
        r=row(f.stem,t,16,a,b,d,a);del r['max_vs_512_px'];archive.append(r)
 s=summary([dict(r,max_vs_512_px=0.) for r in archive])
 for r in s:del r['max_vs_512_px']
 assert len(archive)==192 and s[0]['frames']==s[1]['frames']==31296
 assert max(r['input_residual_px'] for r in records)<1e-10
 assert all(np.isfinite(r['max_xy_px']) for r in archive+records+stress)
 save('archive_clips.csv',archive);save('archive_summary.csv',s)
 print('archive',s,flush=True)
 samples=[]
 rng=np.random.default_rng(238)
 for rep in range(16):
    for n in rng.permutation([0]+ns):
        v=timed[n];l=len(v)
        out=np.empty((l,2));d=np.zeros_like(out);D=dirs(n) if n else None
        fn=(lambda:lib.ring(n,l,.072,1e100,D,v,out,d)) if n else (lambda:lib.four(l,.072,v,out))
        loops=1 if n>=256 else 3 if n else 32
        tic=time.perf_counter_ns()
        for _ in range(loops):fn()
        dt=(time.perf_counter_ns()-tic)*.001/(l*loops)
        if rep>0:samples.append(dict(N=n,trial=rep,us_per_step=dt))
 save('timing_runs.csv',samples);time_sum=[]
 for n in [0]+ns:
    z=[item['us_per_step'] for item in samples if item['N']==n];p25,med,p75=np.percentile(z,[25,50,75])
    time_sum.append(dict(N=n,states=2*n if n else 4,median_us=med,p25=p25,p75=p75))
 save('timing.csv',time_sum)
 meta=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),compiler=subprocess.check_output(['cc','--version']).decode().splitlines()[0],flags=flags)
 (res/'runtime.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
