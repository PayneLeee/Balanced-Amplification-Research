"""New paths, one per seed and profile. Units for endpoints are 7 mm, time in 50 ms."""
import numpy as np
seeds=[1,2,4,6,14,17,18,20,21,22,23,26]
def pathdata(profile,seed):
    kind=['rapid','sparse','variable'].index(profile)
    rng=np.random.default_rng([20261216,85,seed,kind])
    lo,hi=[(5,9),(13,18),(5,18)][kind]
    targets=rng.integers(lo,hi,40)*(-1.)**np.arange(40)
    lengths=np.abs(np.diff(targets,prepend=0))
    rates=np.ones(40)*.14 if kind!=2 else rng.choice([.09,.14,.18],size=40)
    tt=np.cumsum(lengths*.007/rates)
    return np.r_[0.,tt],np.r_[0.,targets*.007]
def planned_share(profile,seed):
    tt,_=pathdata(profile,seed)
    # Use commanded turn instants only, no video or measured response from C.
    t=np.arange(40,201)*.05
    age=t[:,None]-tt[None,1:]
    return ((age>1e-7)&(age<=.5000001)).any(axis=1).mean()
