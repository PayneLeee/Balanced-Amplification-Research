"""Exploratory common gain reduction after physical transfer. Never tune on RMSE."""
from batch import *
def over():
    measurements={}
    for f in Path('runs').glob('J*/result.json'):
        d=json.load(open(f));s=d['spec']
        measurements.setdefault((s['model'],s['Kp'],s['Kv']),[]).append(d['metrics']['eef_jerk_mps3'])
    affected=set()
    for row in csv.DictReader(open('fine_locked.csv')):
        cap=int(row['budget'])
        if row['objective']!='rmse' or cap>30 or row['regime']!=Q3:continue
        a=measurements[(row['model'],float(row['kp']),float(row['kv']))]
        assert len(a)==10
        if np.mean(a)>cap:affected.add(cap)
    print('Re-evaluate all models for caps',sorted(affected),flush=True)
    return affected
def guard(i):
    caps=over()
    # IIR2 and SNA have shared 25/30 configurations.
    for s in tasks(i):
        if s['key'].startswith('J') and (s['budget'] in caps or (s['budget']==30 and 25 in caps and s['model'] in ['IIR2_scaled','SNA'])):
            yield dict(s,key='G'+s['key'][1:],Kp=.90*s['Kp'],Kv=.90*s['Kv'],gain_multiplier=.90)
if __name__=='__main__':run(guard(int(sys.argv[1])))
