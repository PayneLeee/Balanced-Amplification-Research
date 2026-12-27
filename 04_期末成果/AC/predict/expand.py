from task import *
i=int(sys.argv[2])
jobs=[(m,d,name,.048,1.6,10)for d in [2,4,6,0,10]for m in [0,1,3,5]for name in (NAMES if m else ['BA60'])]
runone(i%6,[.09,.14][i//6],0,.25,'extra',jobs)
