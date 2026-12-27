from stats import *
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
named=[]
for f,cols in [('all_candidates.csv',['group','baseline']),('sensitivity.csv',['group','baseline']),('interactions.csv',['model']),('ablation_diff.csv',['first','baseline'])]:
 d=pd.read_csv(f)
 for _,r in d.iterrows():
  named.append(dict(test=f+' '+ ' vs '.join(r[c]for c in cols),p=r.p))
a=pd.DataFrame(named);a['all_holm']=holm(a.p);a.to_csv('all_checks.csv',index=False,float_format='%.10g')
print(a.sort_values("p").head(11).to_string(index=False))
