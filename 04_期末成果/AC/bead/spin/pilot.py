from core import *
l=[]
for s in range(16):
    center,angle,local,obs,p,v=scene(s)
    out,a=full(encode(v,16),cap=1e10)
    l.append(a[:,0])
print('peak',np.percentile(l,[90,95,99,100]),flush=True)
for scale in [.5,1.]:
 for kind in ['normal','fast','turn','spinlow','spin','spinhigh','const','balanced']:
    rec=[]
    for s in range(16):
        center,angle,local,obs,p,v=scene(s,kind)
        v=v*scale;mean=v.mean(axis=1)
        out,a=full(encode(v,16))
        zz=[('BA16',out),('BA4',four(mean)),('EMA',ema(mean,.29)),('IIR2',biquad(mean,iir_map(20,1.1))),('norm',full(encode(mean[:,None],16))[0]),('clip',four(radial(mean,3.0))),('pos',p*0),('Dpos',four(np.diff(p,axis=0,prepend=p[:1])*scale))]
        for model,w in zz:
            q=dynamic(np.stack((.48*p,w/scale)))
            y= q[0][None,:,:]+np.linspace(0,1.5,31)[:,None,None]*q[1][None,:,:]
            x=y[:,20:]-center[None,500::25]
            rec.append([s,model,np.mean(a[:,1]>0),*np.sqrt((x*x).sum(2).mean(1))])
    d=pd.DataFrame(rec);a=d.groupby(1).mean()
    print(scale,kind,round(a.iloc[0,1]*100),','.join('%s:%.2f/%.2f'%(k,r[23],min(r[3:])) for k,r in a.iterrows()),flush=True)
