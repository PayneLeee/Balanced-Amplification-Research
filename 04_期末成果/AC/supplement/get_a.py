from common7 import *
for s in ['Dev','Test']:
 for regime in REGIMES:
    rr=rows(s,regime)
    print(s,regime,len(rr),[len(r['events']) for r in rr],flush=True)
    for r in rr:
        row={k:r[k] for k in ('U','axis','sign','events','sha256')}
        with np.load(r['path']) as z:row['xy']=z['score_xy']
        save_npz(f"input/{s}_{regime}_{r['init']}_{round(100*r['speed'])}.npz",**row)
