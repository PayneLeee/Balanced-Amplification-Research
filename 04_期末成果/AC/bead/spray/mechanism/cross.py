"""Matched trajectory, piece or initial-state bootstrap. No pooling between conditions."""
import pandas as pd, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent
B=S.parent
P=B.parents[1]
Pout=P/'output'/'BA跨任务复核'
Pout.mkdir(parents=True,exist_ok=True)
def make():
    data=[]
    def append(k,g,m='rmse',unit='mm',kind='共同预算，重调滤波与补偿',jerk='jerk500'):
        z=g[g.name.isin(['EMA','BA4','BA16','IIR2'])].copy()
        z['工况']=k;z['单位']=unit;z['分组']=kind;z['误差']=z[m];z['急动度']=z[jerk]
        data.append(z[['工况','分组','单位','seed','name','误差','急动度']])
    glue=pd.read_csv(D/'glue_test.csv')
    spin=pd.read_csv(D/'spin_fit'/'test.csv')
    for k,n in [('normal','工件纯平移'),('fast','平移幅度加倍'),('turn','平移主频加倍'),('index','边走边间歇自转'),('const','边走边持续自转')]:
        append('对心 · '+n,spin[spin.kind==k])
    for k,n in [('normal','正常横摆'),('speed','真实横摆幅度加倍'),('turn','真实横摆主频加倍'),('local','人为局部误匹配')]:
        append('涂胶 · '+n,glue[glue.kind==k])
    d=pd.read_csv(S/'results'/'replicate.csv').replace({'name':{'LP':'IIR2'}})
    r=pd.read_csv(S/'results'/'robust.csv').replace({'name':{'LP':'IIR2'}})
    append('喷涂 · 集中刻点',d[d.pattern=='cluster'],unit='%',jerk='jerk')
    append('喷涂 · 分散刻点',r[r.pattern=='spread_new'],unit='%',jerk='jerk')
    old=pd.read_csv(P/'output'/'BA主线展示'/'匹配平稳度_60条轨迹.csv').rename(columns={'model':'name'}).replace({'name':{'Linear':'BA4','BA':'BA16'}})
    for k,n in [('rmse','全程'),('turn_mm','掉头后半秒'),('other_mm','随后半秒')]:
        append('旧跟踪 · '+n,old,m=k,kind='旧反转实验，BA16 未设上限',jerk='jerk')
    q=pd.read_csv(B/'sat_glue'/'results'/'test.csv').rename(columns={'model':'name'})
    for k,n in [('normal','正常横摆'),('speed','真实横摆幅度加倍'),('turn','真实横摆主频加倍'),('local','人为局部误匹配')]:
        append('旧涂胶 · '+n,q[(q['mode']=='cap')&(q.case==k)],kind='同预算，只调补偿')
    oldspin=pd.concat([pd.read_csv(B/'spin'/('data/part%d.csv'%i)) for i in (0,1)])
    for k,n in [('normal','无自转'),('fast','平移幅度加倍'),('turn','平移主频加倍'),('index','边走边间歇自转')]:
        append('旧对心 · '+n,oldspin[(oldspin.kind==k)&oldspin.rule.isin(['matched','tuned'])],kind='同预算，间歇自转调滤波与补偿，其他只调补偿')
    raw=pd.concat(data,ignore_index=True)
    raw.to_csv(D/'observations.csv',index=False)
    lines=[];pairs=[]
    for k,g in raw.groupby('工况',sort=False):
        v=g.pivot(index='seed',columns='name',values='误差')
        j=g.pivot(index='seed',columns='name',values='急动度')
        assert v.shape[1]==4 and np.isfinite(v.to_numpy()).all()
        n=len(v)
        sam=np.random.default_rng(326008).integers(n,size=(20000,n))
        meta={'工况':k,'单位':g['单位'].iloc[0],'样本数':n,'参数比较':g['分组'].iloc[0]}
        row={**meta}
        for m in ['EMA','BA4','BA16','IIR2']: row[m]=v[m].mean()
        for l,r in [('BA4','EMA'),('BA16','BA4'),('BA16','EMA'),('BA16','IIR2')]:
            dif=(v[l]-v[r]).to_numpy()
            lo,hi=np.percentile(dif[sam].mean(1),[2.5,97.5])
            pairs.append({**meta,'方法A':l,'方法B':r,'A减B':dif.mean(),'下界95%':lo,'上界95%':hi,'A误差更小次数':sum(dif < -1.e-8),'A误差更大次数':sum(dif>1.e-8),'A的急动度':j[l].mean(),'B的急动度':j[r].mean()})
            row[l+'相对'+r+'降低误差(%)']=-100*dif.mean()/v[r].mean()
        lines.append(row)
    res=pd.DataFrame(lines);paired=pd.DataFrame(pairs)
    res.to_csv(Pout/'跨任务均值.csv',encoding='utf-8-sig',float_format='%.8f',index=False)
    paired.to_csv(Pout/'配对差异.csv',encoding='utf-8-sig',float_format='%.8f',index=False)
    print(res.iloc[:14,[0,1,2,4,5,6,7,8,9]].round(4).to_string(index=False))
    print(paired[(paired['方法B']=='EMA')&(paired['方法A']=='BA4')].iloc[:14,[0,6,7,8,9]].round(4).to_string(index=False))
    return res,paired
if __name__=='__main__':make()
