"""Use all remaining LIBERO initial states, unchanged gains, unchanged 30 mm gate."""
from design import *
seeds=[14,17,18,19,*range(20,30),44,47,48,49]
assert set(seeds)==set(range(50))-set(range(10))-set(range(30,40))-set([10,11,12,13,40,41,42,43])-set(screen)
sub=pd.read_csv('reserve_locks.csv').query('period==1 and hz==20 and cap==25')
assert len(sub)==5
jobs(sub,'extend',seeds)
