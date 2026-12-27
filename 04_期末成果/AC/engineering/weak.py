"""Quantizer and finite-readout sensitivity. Same perturbations per clip and method."""
from mechanism import *
from a import beta
def run():
    rows,U,truth,axis,sign,ev,mask=load('Test')
    dev=load('Dev')
    fs=np.quantile(np.abs(flow(dev[1],'BA',.072,0)[dev[-1]]),.999)*GAIN
    print('ADC half range',fs,'beta',beta)
    norms={'BA':series(U,'BA',.072,0)/GAIN,'Modal':modal(U,.072)/GAIN,'EMA':series(U,'EMA',.29,0)/GAIN,'IIR2':series(U,'IIR2',20.,1.1)/GAIN,'FNA':series(U,'FNA',.06,0)/GAIN}
    # standard gain-normalized 2D projection. Quantization occurs before gain compensation.
    data=[]
    for factor in [1.,.25,.1]:
        rng=np.random.default_rng(5543)
        unif=rng.uniform(size=(4,*U.shape))
        for m,norm in norms.items():
            for g in [1.,GAIN]:
                y=norm*g*factor
                xy=y@DIR/4
                for mode in ['float','adc4','adc8','spike2']:
                    if mode=='float':v=xy[None];over=np.zeros(mask.shape)
                    elif mode.startswith('adc'):
                        K=2**(int(mode[-1])-1)-1
                        v=(np.rint(np.clip(xy/fs,-1,1)*K)*fs/K)[None]
                        over=(abs(xy)>fs).mean(-1)
                    else:
                        rates=10+beta*np.maximum(y,0);over=(rates>=100).mean(-1)
                        prob=np.minimum(rates,100)*.0025
                        term=(1-prob)**40;cdf=term.copy()
                        counts=np.zeros(unif.shape,np.int16)
                        for k in range(1,41):
                            hits=unif>cdf
                            if not hits.any():break
                            counts+=hits;term*=(41-k)/k*prob/(1-prob);cdf+=term
                        v=((counts/.1-10)@DIR)/(4*beta)
                    v=v/(g*factor)
                    projected=np.einsum('rnti,ni->rnt',v,axis)
                    valid=mask.sum(1)
                    right=(((projected*sign)>0)*mask).sum(-1)/valid
                    blank=(((abs(projected)<1e-10)*mask).sum(-1)/valid)
                    error=np.sqrt((((v-truth)**2).sum(-1)*mask).sum(-1)/valid)
                    for r,x,w,b,o in zip(rows,error.mean(0),right.mean(0),blank.mean(0),(over*mask).sum(1)/valid):
                        data.append([*r,factor,m,round(g,4),mode,x,w,b,o])
    df=pd.DataFrame(data,columns='regime seed speed amplitude model gain mode rmse correct zero rail'.split())
    df.to_csv('weak_rows.csv',index=False)
    t=df.groupby(['amplitude','model','gain','mode'])[['rmse','correct','zero','rail']].mean().reset_index()
    t.to_csv('weak.csv',index=False)
    print(t.query('model=="BA" and (amplitude==0.1 or amplitude==1)').round(4).to_string(index=False))
    print(t.query('amplitude==0.1 and gain>1 and mode in ["adc4","spike2"]').round(4))
if __name__=='__main__':run()
