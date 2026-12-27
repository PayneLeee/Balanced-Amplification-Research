"""Counterfactual perturbations of the direction-mode state at the 60 ms nominal setting."""
import numpy as np,pandas as pd
from filters import linear_map
# analytical modal solution compared with the RK2 solver at camera instants
A=np.array([[2.2,-3.36],[3.2,-4.36]])/.06
eig,V=np.linalg.eig(A)
def prop(ms):return (V*np.exp(eig*ms/1000))@np.linalg.inv(V)
L=linear_map(.06)[:2,:2]
X=np.array([[1.,-1.],[1.,1.],[1.,0.],[0.,1.]])
Y=pd.DataFrame([dict(t=t,mode=m,initial_E=x[0],initial_I=x[1],norm=np.linalg.norm(prop(t)@x)/np.linalg.norm(x),E=(prop(t)@x)[0],I=(prop(t)@x)[1]) for t in range(0,301) for x,m in zip(X,['opposite','together','E','I'])])
Y.to_csv('modal.csv',index=False)
print(Y.query('t in [50,54,200,300]').round(4).to_string(index=False))
print('discrete first frame',L,'continuous',prop(50))
# Same stable eigenvalues, normal dynamics (orthogonal eigenvectors), hence no transient growth in norm.
print('normal reference maximum norm at 54 ms',np.exp(eig*.054).max())
# Balanced input perturbations of equal marginal variance, different E-I correlations
for rho in [-1,-.5,0,.5,1]:
    C=np.array([[1,rho],[rho,1]])
    outs=[np.sqrt(np.trace(prop(t)@C@prop(t).T)/np.trace(C))for t in [50,100,200]]
    print('rho',rho,outs)
