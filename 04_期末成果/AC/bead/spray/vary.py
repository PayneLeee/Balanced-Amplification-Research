from tune import *
def load(seed,mode,rpm,plugin='image',**opt):
    base=mode if mode in ('line','index','continuous') else 'line'
    p=sample(seed,base,rpm,plugin,**opt)
    # position traces for parameter screening only
    if mode in ('start','stop','travel','both','short','dwell','pulse','dip'):
        j=T;v=p.v
        mob=lambda t: .5-.5*np.cos(np.pi*np.clip((T-t)/.3,0,1))
        a=dict(start=mob(-.3),stop=1.-mob(-.3),travel=mob(.25)-mob(2.45),both=1-mob(.15)+mob(2.1),short=mob(-.25)-mob(1.25),dwell=mob(-.65)-mob(-.25),pulse=mob(.35)-mob(.92)+mob(1.85)-mob(2.42),dip=1-mob(1.2)+mob(1.6))[mode]
        m=np.stack([np.zeros(len(a)),np.cumsum(dt*v*(a-1))],1)
        m-=m[START];p.c+=m;p.pos+=m[::25];p.flow+=np.diff(m[::25],axis=0,prepend=m[:1])[:,None]
        p.enc+=np.diff(m[::25],axis=0,prepend=m[:1])
    return p
def doit(key):
    seed,mode,rpm=key
    p=load(seed,mode,rpm);rows=[]
    for m in ['Pos','BA16','BA4','EMA','LP','Encoder']:
        if m=='LP':params1=[(b,z,0) for b in [2,4,6,10,14,20,40,60] for z in [.35,.7,1.1,2.2]]
        else:params1=params(m)
        rows.append(gridrow(p,m,params1,azs=[90.],gains=np.arange(11)*.2))
    x=pd.concat(rows);x['mode']=mode;x['rpm']=rpm;x['plugin']='image';x['scale']=1
    return x
if __name__=='__main__':
 with ProcessPoolExecutor(6) as e:
    f=pd.concat(e.map(doit,product(range(6),['start','stop','travel','both','pulse','dip','line','index','continuous'],[20,40])))
 f.to_csv('tmp/dev3.csv',index=False)
 b=choose(f)
 print(b.pivot(index=['mode','rpm'],columns='name',values='rms').round(3).to_string())
 print(choose(f,keys[1:]).pivot(index=['rpm'],columns='name',values='rms').round(3))
