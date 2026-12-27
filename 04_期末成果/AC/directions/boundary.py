"""Compare a genuine 4-direction ring (8 states), a 512-direction ring, and 4 states.
Cap on both unit drives after rectification. Substeps & units as in study.py.
Scale the inputs, undo the scale after readout. Only the amount of clipping changes.
"""
from study import *
def test(tag,name,inputs,mean,scales):
 v=reduced(mean,.072)
 for s in scales:
    # control: comparable to removing the unit cap
    cap=1e100 if s==0 else 10.
    scale=s if s>0 else 1.
    ref=None
    for n in sorted(inputs,reverse=True):
        a,d=full(inputs[n]*scale,.072,cap);a/=scale
        if ref is None:ref=a
        err=norm(a-v)
        yield dict(group=tag,clip=name,N=n,cap='off' if not s else '10',scale=scale,frames=len(v),clipped_frames=int((d[:,1]>0).sum()),rectified_frames=int((d[:,0]>0).sum()),diff_max=err.max(),diff_sq_sum=err@err,above_1e10=(err>1e-10).sum(),above_01=(err>.1).sum(),vs_largest_ring_max=norm(a-ref).max(),max_input=inputs[n].max()*scale)
def main():
 f=Path('control.npz')
 if not f.exists():
    root=here.parents[2]/'AC/engineering/runs'
    inputs={p.parent.name:np.load(p)['U'] for series in ['T','M'] for m in ['BA','EMA','IIR2'] for p in root.glob(f'{series}-*-regular-{m}/trajectory.npz')}
    assert len(inputs)==72
    np.savez_compressed(f,**inputs)
 rows=[]
 for key,flow in np.load('optical_flow.npz').items():
    x=flow.astype(float);v=x.mean(1)
    u={n:encode(x,n) for n in [4,16,512]}
    assert np.max(norm(direct(u[4],.072)-full(u[4],.072)[0]))<1e-10
    rows.extend(test('video',key,u,v,[0,.125,.25,.5,1,2]))
 for key,u in np.load('control.npz').items():
    rows.extend(test('chapter3',key,{16:u},np.einsum('tn,nk->tk',u,dirs(16))/4,[0,.5,1,2,4]))
 for f in sorted(Path('input').glob('Test_*.npz')):
    u=np.load(f)['U']
    rows.extend(test('archive',f.stem,{16:u},np.einsum('tn,nk->tk',u,dirs(16))/4,[1]))
 save('boundary_clips.csv',rows)
 out=[]
 for tag,n,cap,s in sorted(set((r['group'],r['N'],r['cap'],r['scale']) for r in rows)):
    t=[r for r in rows if (r['group'],r['N'],r['cap'],r['scale'])==(tag,n,cap,s)]
    tot=lambda k:sum(r[k] for r in t)
    out.append(dict(group=tag,clips=len(t),N=n,cap=cap,scale=s,frames=tot('frames'),clipped_frames=tot('clipped_frames'),rectified_frames=tot('rectified_frames'),max_px=max(r['diff_max'] for r in t),rms_px=(tot('diff_sq_sum')/tot('frames'))**.5,above_1e10=tot('above_1e10'),above_01_px=tot('above_01'),vs_largest_ring_max=max(r['vs_largest_ring_max'] for r in t),max_input=max(r['max_input'] for r in t)))
 save('boundary.csv',out)
 for item in out:print(' '.join(str(f'{v:.4g}' if isinstance(v,float) else v) for v in item.values()))
if __name__=='__main__':main()
