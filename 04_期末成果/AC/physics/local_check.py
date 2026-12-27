import pandas as pd,numpy as np,hashlib,os
from pathlib import Path
def match(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def validate():
    for l in open('SHA256SUMS'):
        h,path=l.split()
        assert match(Path(path))==h,path
    df=pd.read_csv('metrics.csv')
    old=Path('../../project/平衡放大/experiments/neuromorphic_spiking_servo_v2/runs')
    identical=0
    for row in df.query('study=="C" and hz==20').itertuples():
        cond='Q2_Float64_Clean' if row.q=='Q2' else 'Q4_Spiking_Shake'
        ref=old/f'T_{cond}_{row.model}_s{row.seed}'/'trajectory.npz'
        with np.load(ref) as a,np.load(Path('runs',row.key,'trajectory.npz')) as b:
            if all(np.array_equal(a[k],b[k]) for k in a.files):identical+=1
            else:print('difference',row.key)
    print('exact reproduction',identical)
    assert identical==40
    print('physical episodes',len(df),'steps',df.frames.sum(),'contacts',df.contact.sum(),'outside',df.outside.sum())
    for k,expected in [('C',160),('F',150),('J',230),('X',50),('G',200)]:
        assert len(df[df.study==k])==expected,k
    print(df.groupby(['study','level']).intact.agg(['sum','size']))
if __name__=='__main__':validate()
