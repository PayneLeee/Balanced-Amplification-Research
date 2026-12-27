from batch import *
def cross(i,factor=1.):
    seed=i+20
    group="X" if factor==1 else "Y"
    for row in csv.DictReader(open('sensitivity.csv')):
        if not (row['kind']=='1' and row['variant']=='primary' and float(row['margin'])==.05):continue
        m=row['model']
        yield dict(base,init=seed,key=f'{group}20_Q3_{m}_{seed}',model=m,condition=Q3,Kp=factor*float(row['kp']),Kv=factor*float(row['kv']),budget=20,period=2,frames=400)
if __name__=='__main__':
    i=int(sys.argv[1])
    if sys.argv[2]=='frequency':run(s for p in [2,1,0.5,4,3] for s in freq(i,p))
    else:run(cross(i,float(sys.argv[2])))
