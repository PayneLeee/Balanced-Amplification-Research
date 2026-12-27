from task import *
spec=json.load(open('secondary.json'))
m=spec['m'];d=spec['d'];v=spec['speed']
for seed in range(12+int(sys.argv[2]),50,12):
 jobs=[(m,d,name,.048,1.6,10) for name in NAMES]+[(0,d,'BA60',.048,1.6,10)]
 runone(seed,v,4,.25,'second',jobs)
