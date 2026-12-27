"""Hold the nominal radii of all dots fixed. Vary only engraved column pitch."""
import csv,json
from pathlib import Path
import numpy as np
import cv2 as cv
from .validate import OUT,SEEDS,record
from .spread import measure as wide
from . import measure as narrow

def main():
    cv.setNumThreads(1)
    rows=[]
    # Same 40 rpm cases as validate.py.
    for seed in SEEDS:
        res=record(wide,seed,40)
        res['layout']='spread'
        rows.append(res)
    with (OUT/'spread_40rpm.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def compare():
    with (OUT/'sector_measurements.csv').open(newline='') as fp:
        a=[r for r in csv.DictReader(fp) if r['layout']=='sector' and r['rpm']=='40']
    with (OUT/'spread_40rpm.csv').open(newline='') as fp:
        b=list(csv.DictReader(fp))
    assert len(a)==len(b)==128
    for u,v in zip(a,b):
        for col in ['seed','rpm','sign','speed_mm_s','center_rmse_mm','bolts_minus_true_mm']:
            assert u[col]==v[col],(u['seed'],col,u[col],v[col])
    pairs=np.array([[float(r['all24_minus_contour_mm']) for r in s] for s in [a,b]])
    result=dict(n=len(a),n_larger_sector=int((pairs[0]>pairs[1]).sum()),
                median_paired_difference_mm=float(np.median(pairs[0]-pairs[1])),
                median_sector_mm=float(np.median(pairs[0])),median_spread_mm=float(np.median(pairs[1])),
                max_spread_angle_err_deg=max(float(r['angle_max_deg']) for r in b),
                max_spread_registration_err_mm=max(float(r['registration_max_mm']) for r in b))
    text=json.dumps(result,indent=2)
    print(text)
    (OUT/'pitch_comparison.json').write_text(text+'\n')

if __name__=='__main__':
    main()
    if (OUT/'sector_measurements.csv').exists():compare()
