from fine import *
z=np.load(root/'raw/i07_0.npz')
try:
    for j,m in enumerate(MODELS):
        d=trial(7,0,[0],[12],[m])
        r=d['b'][0,0,0]-z['b'][j,0,0]
        a=d['a'][0,0,0]-z['a'][j,0,0]
        print('A',m,abs(a).max(0))
        print('B',m,abs(r).max(0))
        print('rows',m, np.where(np.max(abs(r),axis=1)>0)[0])
        print('actions',r[:,6:9].T)
    d=trial(7,0,[0],[12])
    for j,m in enumerate(MODELS):
        r=d['b'][j,0,0]-z['b'][j,0,0]
        print('partial cache',m,abs(r).max(0),np.where(np.max(abs(r),axis=1)>0)[0])
finally:batch.Reuse.release()
