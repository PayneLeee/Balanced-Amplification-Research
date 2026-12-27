from pilot import *
def rdk2(seeds,coherence=.25,events=24,bad=.0,n=120):
    Y=[];X=[]
    for s in seeds:
        rng=np.random.default_rng(s)
        dirs=[]
        while len(dirs)<n:
            count=int(rng.integers(8,25))
            nxt=(dirs[-1]+int(rng.choice([4,6,8,10,12])))%16 if dirs else int(rng.integers(16))
            dirs.extend([nxt]*count)
        y=np.array(dirs[:n])
        is_bad=rng.random(n)<bad
        dx=(y+is_bad*8)%16
        tuning=np.maximum(np.cos(phi[dx,None]-phi[None]),0)
        probs=(1-coherence)/16.+coherence*tuning/tuning.sum(1,keepdims=True)
        x=rng.multinomial(events,probs)
        Y.append(y);X.append(x)
    return np.stack(X).astype(float)/events,np.stack(Y)
if __name__=='__main__':
 for j,(c,ev,b) in enumerate([(.25,24,0),(.5,24,0),(.25,24,.05),(.5,24,.05)]):
        Z,Y=rdk2(range(64),c,ev,b)
        data=pilot(Z,Y)
        print(c,ev,b,data.pivot(index='label',columns='model',values='score').round(4).to_string(),flush=True)
        data.to_csv(f'wide{j}.csv',index=False)
