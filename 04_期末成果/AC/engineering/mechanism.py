"""Mechanism check using real, unpadded frames and a paired loss-of-input perturbation."""
from tune import *
from common7 import GAIN,DIR,SUB
def modal(U,tm):
    # Linear version of the entire population, preserving all modes for spike readout.
    # Constant, harmonic and remaining (zero recurrent gain) subspaces.
    def mat(j):
        R=np.array([[j-1,-1.05*j,1.],[j,-1.05*j-1,.25],[0.,0.,0.]])*(.05/SUB/tm)
        return np.linalg.matrix_power(np.eye(3)+R+.5*R@R,SUB)
    W=[mat(j)for j in (8,3.2,0)]
    P=DIR@DIR.T/8
    dc=U.mean(axis=-1,keepdims=True);u1=U@P
    out=np.zeros_like(U)
    for M,X in zip(W,(dc,u1,U-u1-dc)):
        y=np.zeros_like(X[:,0]);z=y.copy()
        for t,u in enumerate(X.transpose(1,0,2)):
            y,z=M[0,0]*y+M[0,1]*z+M[0,2]*u,M[1,0]*y+M[1,1]*z+M[1,2]*u
            out[:,t]+=y
    return out
def transient():
    # Stable first-harmonic system: normalized initial E-I contrast, zero input
    tm=.06;j=3.2
    A=np.array([[j-1,-j*1.05],[j,-j*1.05-1.]])/tm
    lam,V=np.linalg.eig(A)
    print('decay rates',lam)
    out=[]
    for t in np.arange(0,301)*.001:
        R=(V*np.exp(lam*t))@np.linalg.inv(V)
        out.append([t*1000,*[np.linalg.norm(R@np.array(x))/np.sqrt(2)for x in [[1,-1],[1,1]]],np.linalg.svd(R,compute_uv=False)[0]])
    d=pd.DataFrame(out,columns=['ms','differential','common','max'])
    print(d.iloc[d.differential.idxmax()]);d.to_csv('transient.csv',index=False)
def real():
    rows,U,truth,axis,sign,ev,mask=load('Test')
    files=sorted(Path('input').glob('Test*.npz'))
    lengths=[]
    for f in files:
        with np.load(f)as z:lengths.append(len(z['U']))
    valid=np.arange(U.shape[1])[None,:]<np.array(lengths)[:,None]
    out=[]
    for tm in [.06,.072]:
        ba=series(U,'BA',tm,0);lin=flow(U,'Linear',tm,0);other=modal(U,tm)
        dist=np.linalg.norm(ba@DIR/(4*GAIN)-lin,axis=2);ydiff=abs(ba-other).max(axis=2)
        for i,(reg,seed,speed) in enumerate(rows):
            e=dist[i,valid[i]]
            out.append([reg,seed,speed,tm,len(e),e.max(),e.mean(),(e>1e-10).sum(),ydiff[i,valid[i]].max()])
        print(tm,dist[valid].max(),ydiff[valid].max(),(dist[valid]>1e-10).sum())
    pd.DataFrame(out,columns='regime seed speed tau n max_diff mean_diff above_1e10 max_activity_diff'.split()).to_csv('equivalence.csv',index=False)
def loss():
    # Evaluate paired occlusions. The network receives 0 for k frames after each event.
    rows,U,truth,axis,sign,ev,mask=load('Test')
    stats=[];ii=np.arange(len(rows))[:,None,None]
    for k in [1,2,4,6,8]:
        j=ev[:,:,None]+np.arange(k)
        idx=ev[:,:,None]+np.arange(12)
        for mode in ['blank','isotropic']:
            Z=U.copy();Z[ii,j]=0. if mode=='blank' else .05
            b=flow(Z,'BA',.072,0);l=flow(Z,'Linear',.072,0)
            if mode=='blank':baseb=b;basel=l
            gd=truth[ii,idx]
            for i,(reg,seed,speed) in enumerate(rows):
                B=b[i,idx[i]];L=l[i,idx[i]]
                def err(x):return np.sqrt(np.mean(np.sum((x-gd[i])**2,axis=-1)))
                stats.append([reg,seed,speed,k,mode,err(B),err(L),np.max(np.linalg.norm(B-L,axis=-1)),
                              np.max(np.linalg.norm(B-baseb[i,idx[i]],axis=-1)),np.max(np.linalg.norm(L-basel[i,idx[i]],axis=-1))])
    d=pd.DataFrame(stats,columns='regime seed speed missing mode BA Linear max_delta nonlin_shift lin_shift'.split())
    d['gap']=d.Linear-d.BA
    print(d.groupby(['mode','missing'])[['BA','Linear','gap','max_delta','nonlin_shift']].mean().round(7))
    d.to_csv('loss.csv',index=False)
if __name__=='__main__':transient();real();loss()
