from batch import *
# All frames are rendered anew in MuJoCo, including for the candidate selected in development.
periods=[.5,1,2]
dev=[10,11,12,13,40,41,42,43]
def trial(seed,period,hz,cap,model,kp,kv,phase,group):
    return dict(base,init=seed,key=f'{group}_{period}_{hz}_{cap}_{model}_{seed}',model=model,condition=Q3,Kp=kp,Kv=kv,budget=cap,period=period,hz=hz,offset=phase,frames=200)
if __name__=='__main__':
    group=sys.argv[1];i=int(sys.argv[2])
    if group=='dev':
        run([trial(dev[i%8],periods[j],20,0,'BA',1.4,4.2,0,'dev') for j in [i//8]])
    else:
        run(json.load(open(group+'.json'))[i])
