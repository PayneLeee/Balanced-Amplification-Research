from batch import *
seeds=[0,3,5,7,8,9,19,24,25,27,28,44]
params=dict(BA=(1.35,5.535),EMA=(1.44,5.670),FNA=(1.44,3.510),IIR2_scaled=(1.44,4.995),SNA=(1.53,6.885),common=(1.4,4.2))
models=list(params)[:-1]
def tasks_b(seed):
    for c,(kp,kv) in params.items():
        for m in models:
            yield dict(base,key=f'B-{seed}-{c}-{m}',init=seed,condition=Q3,model=m,Kp=kp,Kv=kv,hz=20,frames=200,period=1,offset=0,controller=c)
    for kp in sorted(set(k for k,v in params.values())):
        yield dict(base,key=f'B-{seed}-P{kp}-NoFF',init=seed,condition=Q3,model='No-FF',Kp=kp,Kv=0,hz=20,frames=200,period=1,offset=0,controller=f'P{kp}')
if __name__=='__main__':run(tasks_b(seeds[int(sys.argv[1])]))
