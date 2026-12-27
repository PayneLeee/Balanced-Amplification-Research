"""Deterministic readout diagnostic. No simulator or test-set retuning."""
from pathlib import Path
import json, csv, sys
import numpy as np
D = Path(__file__).resolve().parent
root = D.parent / "engineering"
sys.path.insert(0,str(root))
from filters import Filter, DT
params=json.loads((root/'params.json').read_text())
assert DT == 0.05
models = ['Linear','EMA','Euro','IIR2','AB','KF']
# 200 stationary frames settle the covariance. A positive pulse then a full stop.
rows=[]
with (D/'series.csv').open('w') as fp:
    w=csv.writer(fp)
    w.writerow(['model','pulse_frames','frame_from_stop','input','estimate'])
    for frames in [1,2,4,8,20,100]:
        for m in models:
            name = 'BA4' if m=='Linear' else m
            f=Filter(m,*params[m])
            for _ in range(200):f.step(np.zeros(2))
            y=[]
            for t in range(-frames,100):
                x=float(t<0)
                v=float(f.step(np.array([x,0.]))[0])
                y.append(v)
                w.writerow([name,frames,t,x,v])
            after=np.array(y[frames:])
            rows.append([name,frames,y[0],y[frames-1],after[0],after[1],after[2],
                         max(0.,-after.min()),sum(np.maximum(0,after)),sum(np.maximum(0,-after)),sum(abs(after))])
with (D/'summary.csv').open('w') as fp:
    w=csv.writer(fp)
    w.writerow(['model','pulse_frames','onset','last_active','stop1','stop2','stop3','peak_false_reverse','positive_tail','negative_tail_abs','absolute_tail'])
    w.writerows(rows)
for r in rows: print(*r[:2],*[round(float(x),4) for x in r[2:]])
