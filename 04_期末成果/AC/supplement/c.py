from b import *
from paths_c import seeds,pathdata
def moving(motion,elapsed):
    if '_period' not in motion:return verify_env.base_offset(motion,elapsed)
    mid=motion['_center'];s=motion['_speed'];u=elapsed-mid/s
    d=elapsed*s if u<0 else mid+np.interp(u,*schedule)
    return motion['_ax']*d
verify_env.r.movable_offset=moving
seed=seeds[int(sys.argv[1])]
for profile in ['rapid','sparse','variable']:
    schedule=pathdata(profile,seed)
    # Recreate environment for each profile, including initial simulation copy.
    if Reuse.last is not None: Reuse.last=None
    run([dict(base,key=f'C-{seed}-{profile}-{c}-{m}',init=seed,profile=profile,condition=Q3,model=m,Kp=params[c][0],Kv=params[c][1],hz=20,frames=200,period=1,offset=0,controller=c)
         for c in ['common','BA'] for m in ['BA','FNA','EMA','IIR2_scaled']])
