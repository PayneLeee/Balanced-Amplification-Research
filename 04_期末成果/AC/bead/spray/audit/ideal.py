"""Constant-offset whole-turn check. Uses no development or holdout outputs.
Run python3 -B audit/ideal.py. The baseline dose is shared by every offset.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from scipy.stats import ncx2
from scipy.integrate import simpson
from scipy.optimize import minimize_scalar
import numpy as np
import pandas as pd

S=10.5
INNER,OUTER,TRACK=33.,49.,41.
R=TRACK+S*S/(2*TRACK)
A=np.pi*(OUTER**2-INNER**2)
def mass(a):
    return ncx2.cdf((OUTER/S)**2,2,(a/S)**2)-ncx2.cdf((INNER/S)**2,2,(a/S)**2)
DOSE=A/mass(R)
def metrics(a):
    # X,Y with independent isotropic Gaussian spray yield a noncentral
    # chi-square law for (X^2+Y^2)/S^2, exactly averaged over a full turn.
    r=np.linspace(INNER,OUTER,1001)
    H=DOSE*ncx2.pdf((r/S)**2,2,(a/S)**2)/(np.pi*S*S)
    mu=simpson(H*2*np.pi*r,x=r)/A
    assert np.isclose(mu,DOSE*mass(a)/A,atol=1.e-9,rtol=1.e-9)
    return dict(radius=a,rmse=100*np.sqrt(simpson((H-1)**2*2*np.pi*r,x=r)/A),
                eff=100*mass(a),mean=mu,minH=H.min(),maxH=H.max())
def main():
    best=minimize_scalar(lambda a:metrics(a)['rmse'],bounds=(INNER,OUTER),method='bounded')
    tangential=np.sqrt(max(best.x**2-R**2,0.))
    print('Nominal radius',R,'optimal in band',best.x,'equivalent lag',tangential)
    rows=[]
    for lag in sorted([*np.arange(81)*.1,tangential]):
        for az,radius in [(0.,np.hypot(R,lag)),(90.,R-lag)]:
            rows.append(dict(az=az,lag=lag,**metrics(radius)))
    table=pd.DataFrame(rows)
    table.to_csv(Path(__file__).with_name('ideal.csv'),index=False)
    print(table[table.lag.isin([0.,1.,3.,tangential,5.,8.])].round(6).to_string(index=False))
if __name__=='__main__':main()
