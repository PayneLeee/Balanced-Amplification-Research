"""Short two-direction bursts over independent machined patterns."""
from pathlib import Path
import json, time
import numpy as np
import cv2 as cv
try:
    from .validate import trial
except ImportError:
    from validate import trial

def run(n=512):
    cv.setNumThreads(1)
    start=time.perf_counter()
    records=[]
    for seed in range(870000,870000+n):
        sign=1 if seed%2==0 else -1
        records.append(trial(seed,80,133,sign,.1,frames=4))
    results=dict(first_seed=870000,last_seed=seed,patterns=len(records),frames=4*n,
                 peak_dtheta_deg=39.9,max_rotation_error_deg=max(r['rotation_max_deg'] for r in records),
                 max_initial_feature_error_mm=max(r['rotation_of_initial_points_max_mm'] for r in records),
                 max_registration_error_mm=max(r['registration_max_mm'] for r in records),
                 max_contour_error_mm=max(r['contour_peak_mm'] for r in records),
                 max_center_rmse_mm=max(r['center_rmse_mm'] for r in records),
                 elapsed_s=time.perf_counter()-start)
    text=json.dumps(results,indent=2,allow_nan=False)
    print(text)
    Path(__file__).with_name('image_stress.json').write_text(text+'\n')
if __name__=='__main__':run()
