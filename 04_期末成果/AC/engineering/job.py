from batch import *
from paths_c import seeds,pathdata
from itertools import product
models=['BA','Linear','KF','AB','Euro','IIR2','EMA','KFpos','ABpos']
dev=[10,11,12,13,40,41,42,43]
def job(seed,m,label,profile='regular',kv=4.2):
    return dict(base,init=seed,key=f'{label}-{seed}-{profile}-{m}',condition=Q3,model=m,Kp=1.4,Kv=kv,hz=20,frames=200,period=1,offset=0,controller=label,profile=profile)
def moving(motion,elapsed):
    if '_period' not in motion:return verify_env.base_offset(motion,elapsed)
    mid=motion['_center'];s=motion['_speed'];u=elapsed-mid/s
    d=elapsed*s if u<0 else mid+np.interp(u,*schedule)
    return motion['_ax']*d
if __name__=='__main__':
    group=sys.argv[1];i=int(sys.argv[2])
    if group=='dev':
        keys=list(product(dev,models,[2.1,4.2,7.5]))
        run([job(seed,m,'D'+str(int(kv*10)),kv=kv) for seed,m,kv in keys[i*18:(i+1)*18]])
    elif group=='fixed':
        seed=seeds[i]
        run([job(seed,m,'T') for m in models+['BA60','Lin60']])
        schedule=pathdata('variable',seed)
        Reuse.last=None;verify_env.r.movable_offset=moving
        run([job(seed,m,'T','variable')for m in models+['BA60','Lin60']])
    elif group=='match':
        seed=seeds[i]
        run([job(seed,m,'M',kv=v) for m,v in json.load(open('match.json')).items()])
    else:raise ValueError(group)
