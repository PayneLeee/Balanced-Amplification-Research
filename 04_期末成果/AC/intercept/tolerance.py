"""Exploratory radius sweep for the three earliest launches, with a common 25 mm enclosing bound."""
from run import *
import run
# The collision geom is massless with a single explicit pair. Compile at the maximum radius,
# retain its conservative broadphase bound and set the cylinder radius for narrowphase.
def large(xml):return orig(xml.replace('size="0.018 0.003"', 'size=".025 .003"').replace('size=".018 .003"', 'size=".025 .003"'))
run.orig=large
dest=root/'extra';dest.mkdir(exist_ok=True)
i=int(sys.argv[1])
try:
    for seed in seeds[i::12]:
        env=verify_env.DynamicEnv(init=seed,speed=.14,phase_seconds=6.,camera_size=128,period=1.)
        M=env.raw.sim.model._model
        disk=M.geom('disk')
        assert abs(disk.size[0]-.025)<1e-10 and disk.rbound>=.025
        for model in ['Linear','KF','AB','EMA']:
            cache={}
            for radius in [12,22,25]:
                disk.size[0]=radius*.001
                for launch in [50,51,54]:
                    key=f'r{radius}_{seed}_{model}_{launch}'
                    f=dest/(key+'.npz')
                    if f.exists():continue
                    a,b,_=episode(seed,model,launch,4.2,cache=cache)
                    with np.load(root/'raw'/f'fixed_{seed}_{model}_{launch}.npz') as ref:
                        assert np.max(abs(ref['b'][:launch,:]-b[:launch,:]))<1e-7
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    np.savez_compressed(dest/(key+'.tmp.npz'),a=a[1200:],b=b,kv=4.2,pre_force=a[:1200,6].max())
                    (dest/(key+'.tmp.npz')).replace(f)
                    print('done',time.time(),key)
finally:
    if batch.Reuse.last:batch.Reuse.release()
