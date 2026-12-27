"""How much does choosing one update phase per state change the comparison?"""
import pandas as pd
x=pd.read_csv('metrics.csv').query('study=="C"')
a=pd.read_csv('../sweeps/cadence.csv').query('type=="FF" and regime in ["Q2_Float64_Clean","Q4_Spiking_Shake"]')
a['q']=a.regime.str[:2]
a=a[a.model.isin(x.model)&a.seed.isin(x.seed)]
keys=['q','hz','seed','model','phase']
joined=x.merge(a,on=keys,suffixes=['','_offline'],validate='one_to_one')
assert len(joined)==160
def delta(t,f):
    y=t.groupby(['q','hz','model'])[f].mean().unstack()
    return y.IIR2_scaled-y.BA
table=pd.DataFrame(dict(physics=delta(joined,'rmse'),offline_same_phase=delta(joined,'rmse_offline'),offline_all_phases=delta(a,'rmse')))
table.to_csv('phase_sensitivity.csv');print(table.round(3))
