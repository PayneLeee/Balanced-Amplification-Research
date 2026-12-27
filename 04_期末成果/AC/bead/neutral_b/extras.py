"""Exploratory diagnostics on the pre-specified baseline condition. No optimization."""
from validate import *
X,Y=rdk2(range(1000,1128),*groups[0])
turn=np.c_[np.zeros(len(Y),bool),Y[:,1:]!=Y[:,:-1]]
age=np.arange(Y.shape[1])[None]-np.maximum.accumulate(turn*np.arange(Y.shape[1]),axis=1)
valid=np.tile(np.arange(120)[None,:]>=3,(128,1))
tau=next(x['tau'] for x in json.load(open('settings.json')) if x['readout']=='raw' and x['model']=='BA')
rows=[]
for s in json.load(open('settings.json')):
    if not s['readout']=='raw': continue
    m=s['model']
    for conf in ['base','same_uncoupled','nearest3']:
        if conf=='same_uncoupled' and m!='BAnoc':continue
        if conf=='nearest3' and m not in ('EMA','IIR2'):continue
        x=(X+.5*np.roll(X,1,-1)+.5*np.roll(X,-1,-1))/2 if conf=='nearest3' else X
        t=s['tau'] if conf!='same_uncoupled' else tau
        pred=full(x,m,t) if m in ['BA','BAnoc'] else modal(x,m,t,s['zeta'])
        err=(pred.argmax(-1)-Y)%16
        c=(np.minimum(err,16-err)<=1)
        for name,mask in [('first150',age<3),('later',age>=3),('all',np.ones_like(valid))]:
            rows.append((m,conf,name,c[mask&valid].mean()))
d=pd.DataFrame(rows,columns=['model','condition','phase','accuracy'])
d.to_csv('extra.csv',index=False);print(d.pivot(index=['condition','model'],columns='phase',values='accuracy').round(4))
maxerr=[]
for m in ['BA','BAnoc']:
    f=FrozenFilter('BA');f.p=dict(f.p,tau=tau)
    if m=='BAnoc':
        f.we[:]=f.p['J']/16; f.wi[:]=f.p['k']*f.p['J']/16
    a=np.array([f.step(v) for v in X[0]])
    b=full(X[:1],m,tau)[0]
    maxerr.append(np.max(abs(a-b)))
print(maxerr)
