import json,csv,math
from pathlib import Path
r=json.loads(Path('verified.json').read_text())
g=88/29
with open('stop.csv','w') as file:
 out=csv.writer(file);out.writerow(['t_ms','BA_fraction','SNA_fraction','BA_output','SNA_output'])
 for t in range(241):
  a=(r['ba'][t]+1)/2
  b=(r['sn'][t]+1)/2
  assert abs(a*g-(15.75*math.exp(-t/60)-(15.75-g)*math.exp(-1.16*t/60)))<1e-10
  assert abs(b-math.exp(-t/60/g))<1e-10
  out.writerow([t,a,b,a*g,b*g])
  if t in [0,200]:print(t,a,b,a*g,b*g)
