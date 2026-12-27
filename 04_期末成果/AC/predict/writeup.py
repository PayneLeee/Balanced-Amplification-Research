import base64
from pathlib import Path
import pandas as pd,numpy as np,json,os
os.chdir(Path(__file__).resolve().parent)
df=pd.read_csv('episodes.csv')
spec=json.load(open('selected.json'));extra=json.load(open('secondary.json'))
main=pd.read_csv('primary.csv');sen=pd.read_csv('sensitivity.csv');inter=pd.read_csv('interactions.csv')
h=spec['m']*50;g=spec['d']*50
a=main.query("group=='primary'");b=main.query("group=='second'")
names=dict(BA='BA',IIR2='二阶低通',EMA='EMA',KF='Kalman',AB='α-β',none='零预测')
def pval(v):return ('<0.001'if v<.001 else f'{v:.3f}')
def table(t,inter=False):
 if inter:
  rows=[[names[r.model],f'{r.triple_diff_pp:+.1f}',f'[{r.lo:+.1f}, {r.hi:+.1f}]',pval(r.holm)]for r in t.itertuples()]
  h=['对手','三重差分','95% 区间','校正后 p']
 else:
  rows=[[names[r.baseline],f'{r.ba}/{r.n}',f'{r.base}/{r.n}',f'{r.wins} / {r.losses}',f'{r.diff_pp:+.1f}',f'[{r.low:+.1f}, {r.high:+.1f}]',pval(r.p_holm)]for r in t.itertuples()]
  h=['对手','BA','对手成功','胜 / 负','差值（百分点）','95% 区间','校正后 p']
 return pd.DataFrame(rows,columns=h).to_html(index=False,border=0)
def grid(v,lead):
 t=df.query('stage in ["dev","extra"] and speed==@v and lead==@lead')
 q=[]
 for (gap,horizon),r in t.groupby(['gap','T']):
  counts=r.groupby('model').success.sum().to_dict()
  n=r.seed.nunique()
  diff=100*(counts['BA']-max(counts[m]for m in ['IIR2','EMA','AB','KF']))/n if horizon else None
  q.append(dict(gap=int(gap),T=int(horizon),diff=diff,n=n,**counts))
 return q
u=df.query('stage=="test" and T==@h and gap==@g and rep==0')
bars={m:int(u[u.model==m].success.sum())for m in list(names)[:-1]}
bars['none']=int(df.query('stage=="test" and T==0').success.sum())
data=json.dumps(dict(bars=bars,init=[h,g],grids=[grid(.14,400),grid(.14,500),grid(.09,500)]),ensure_ascii=False)
def repeat_table():
 d=pd.read_csv('all_candidates.csv').query('group=="replicate"')
 return table(d)
def series():
 rows=[]
 for label,sub in df.query('stage=="test" and rep==0 and T>0').groupby(['T','gap']):
  rows.append((f'预测 {label[0]} · 时机 {label[1]} ms',sub))
 rows += [('同误差预算锁参',u[u.model.isin(['BA72','IIR2matched','EMAmatched','AB','KF'])].replace({'model':{'BA72':'BA','IIR2matched':'IIR2','EMAmatched':'EMA'}})),('实时相机 · 14 cm/s',df.query('stage=="live"')),('9 cm/s · 下探 400 ms',df.query('stage=="slow" and lead==400 and T>0')),('9 cm/s · 下探 500 ms',df.query('stage=="slow" and lead==500 and T>0'))]
 return pd.DataFrame([[label]+[str(sub[sub.model==m].success.sum())+'/38'for m in list(names)[:-1]]for label,sub in rows],columns=['条件',*list(names.values())[:-1]]).to_html(index=False,border=0)
def split_table():
 q=pd.read_csv("ablation_rates.csv").set_index("mode")
 labels={"none":"全程零预测","before":"仅反转前预测","after":"从反转帧开始预测","all":"全程预测"}
 rows=[[v,f"{int(q.loc[k,'wins'])}/38",f"{q.loc[k,'gap']:.2f} mm",f"{q.loc[k,'height']:.2f} mm",f"{q.loc[k,'lift']:.2f} mm"] for k,v in labels.items()]
 return pd.DataFrame(rows,columns=["BA 预测开关","稳定抓起","闭合帧水平距离","闭合帧手部高度","最终平均抬升"]).to_html(index=False,border=0)
def highlight():
 z=pd.read_csv("all_candidates.csv").query('group=="replicate"').set_index('baseline')
 cols=["估计器","共享参考画面","实时画面","BA 领先幅度","校正后 p"]
 rows=[]
 for m in ["BA","EMA","IIR2","AB","KF"]:
  def rate(stage):
   x=df[(df.stage==stage)&(df.model==m)].success
   return f"{100*x.mean():.1f}%（{int(x.sum())}/{len(x)}）"
  v=['—','—'] if m=='BA' else [f"{z.loc[m,'diff_pp']:+.1f} 个百分点",f"{z.loc[m,'holm12']:.5f}"]
  rows.append([names[m],rate('repeat'),rate('live2'),*v])
 return pd.DataFrame(rows,columns=cols).to_html(index=False,border=0)
def publish(content):
 base=sen[sen.group=='test_vs_none'].iloc[0]
 info=dict(highlight=highlight(),film=base64.b64encode(Path("../../output/位置预测与抓取时机_配对慢放.mp4").read_bytes()).decode(),data=data,primary=table(a),secondary=table(b),inter=table(inter,True),replicatable=repeat_table(),splittable=split_table(),n=f'{len(df)+114:,}',setting=f'开发组按 BA 相对于最强对手的成功率差选出主条件。目标速度 14 cm/s，预测 {h} ms，在参考反转后 {g} ms 发出闭合指令，下探提前 400 ms。',sensitivity=series(),**content)
 html=Path('report.html').read_text()
 for k,val in info.items():html=html.replace('@@'+k+'@@',val)
 assert '@@' not in html
 Path('../../output/预测位置控制与反转时机_抓取实验.html').write_text(html)
if __name__=='__main__':publish(json.load(open('content.json')))
