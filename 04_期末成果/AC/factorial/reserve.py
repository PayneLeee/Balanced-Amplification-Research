"""Exploratory follow-up for cells outside the physical jerk cap; separate from confirm."""
from design import *
kt=['period','hz','cap']
fix=pd.read_csv('screen_summary.csv').query('legal==False')[kt]
sub=fix.merge(pd.read_csv('locks.csv'),on=kt)
sub[['kp','kv']]*=.90
sub.to_csv('reserve_locks.csv',index=False)
assert len(sub)==5*len(fix)
jobs(sub,'reserve',screen)
