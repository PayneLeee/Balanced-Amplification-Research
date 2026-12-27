"""Export auditable statistics and representative fixed-gain controls."""
from extra import *
CN={'normal':'原工件','speed':'横摆振幅和速度加倍','gain4':'同一工件编码放大四倍','turn':'主摆动频率加倍','local':'每秒一次局部异常','clean':'无异常','base':'每秒一次局部异常','half_rate':'每两秒一次异常','double_rate':'每秒两次异常','frac16':'约六分之一局部点异常','frac12':'约二分之一局部点异常',**{f'amp{x}':f'单点误移{x}像素' for x in [5,10,15,20,40]}}
NAMES_CN={'BA4':'四状态','BA16':'16方向饱和','BA512':'512方向饱和','BA16_open':'16方向无上限','BA4_clip':'四状态输出限幅','BA4_post':'四状态输出限幅','BA4_pre':'四状态输入限幅','IIR2':'二阶低通','IIR2_clip':'二阶低通输出限幅','EMA':'指数平滑','BA4_median':'局部中位数＋四状态','BA4_preDev':'四状态输入限幅（开发定阈值）','BA4_postDev':'四状态输出限幅（开发定阈值）','BA16_mean':'先取平均向量再16方向饱和'}
def extra_example():
    limits=json.loads(Path('more/limits.json').read_text())
    info=[]
    for k,case in [('normal','clean'),('gain4','gain4'),('local','base')]:
        s=7118
        p=Path('examples')/f'{k}_fixed_{s}'
        b,pos,vec,mean,mult,counts=view(case,s)
        u=np.maximum(np.einsum('ij,kj->ik',mean,D(16)),0.)
        y={'BA16_mean':ring(u)[0],'BA4_pre':four(clamp(mean,CLIP)),'BA4_preDev':four(clamp(mean,limits['BA4_preDev'])),'BA4_postDev':clamp(four(mean),limits['BA4_postDev'])}
        for m,v in y.items():
            disp=v[:,0]/mult*sensor.MM_PER_PX*.001
            r=control(pos,disp,1.,KP,24.,ref=b,lag=0)
            np.savez_compressed(p/(m+'.npz'),**r,board_y=b,pos=pos,disp=disp,kv=1.,kp=KP,rate=24.,lag=0,mean=mean/mult,scale=mult,flow_fault_counts=counts)
        for f in sorted(p.glob('*.npz')):
            with np.load(f) as z:
                assert np.array_equal(z['board_y'],b) and np.array_equal(z['pos'],pos)
                assert (z['flow_fault_counts']==counts).all() and z['kv']==1 and z['kp']==.48
                st=score({'tip':z['tip'],'cmd':z['cmd']},b)
                info.append(dict(case=k,model=f.stem,seed=s,**st))
        np.savez_compressed('more/flow_'+k+'_7118.npz',vectors=np.concatenate(vec),edges=np.r_[0,np.cumsum([len(v) for v in vec])],scale=mult,fault_counts=counts)
    pd.DataFrame(info).to_csv('more/examples.csv',index=False)
def stats():
    x=pd.read_csv('more/rows.csv')
    assert len(x)==32*len(COND)*len(NAMES)
    assert not x.duplicated(['seed','case','model']).any()
    t=x.groupby(['case','model']).mean(numeric_only=True).reset_index()
    t.to_csv('more/summary.csv',index=False)
    ix=np.random.default_rng(330005).integers(0,32,(20000,32));rows=[]
    for k in COND:
        for col in ['rmse','cover','jerk500','longest','in10','in20']:
            w=x[x.case==k].pivot(index='seed',columns='model',values=col)
            for m in NAMES[1:]:
                delta=(w.BA16-w[m]).values
                lo,hi=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
                rows.append(dict(case=k,contrast='BA16-'+m,metric=col,diff=delta.mean(),lo=lo,hi=hi,pos=(delta>1.e-7).sum(),neg=(delta< -1.e-7).sum()))
    pd.DataFrame(rows).to_csv('more/paired.csv',index=False)
    q=pd.read_csv('results/summary.csv')
    z=pd.read_csv('results/sensor_stats.csv').set_index('case')
    cols=['case','model','mode','gain','cover','rmse','jerk500','longest','sat16_pct']
    q['sat16_pct']=q.case.map(z.cap_pct); t['mode']='fixed';t['gain']=1.
    u=pd.concat([q[cols].assign(batch='原验证 7100–7131'),t[cols].assign(batch='补充验证 7200–7231')],ignore_index=True)
    u['case']=u.case.map(CN);u['model']=u.model.map(NAMES_CN);u['mode']=u['mode'].map(dict(fixed='固定补偿',cap='按平稳上限调整补偿'))
    u.columns=['工况','方法','控制设置','补偿系数','带内长度百分比','横向均方根偏差毫米','500Hz末端急动度米每秒三次方','平均最长连续出界毫米','该工况16方向触顶帧百分比','测试批次']
    u.to_csv('中文结果.csv',encoding='utf-8-sig',float_format='%.6f',index=False)
    for col in ['rmse','cover']:
        print(col)
        print(t.pivot(index='case',columns='model',values=col).loc[list(COND),NAMES].round(3).to_string())
    print(t.query('case=="base"')[['model','rmse','cover','jerk500']].round(3))
    print('max margin constraint checks',x.margin.min(),x.tau_ratio.max(),x.maxheight.max())
if __name__=='__main__':extra_example();stats()
