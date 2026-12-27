"""Time-align the signed gap on the incident axis, without using contact to select trials."""
from analyze import *
def trace(path):
    with np.load(path) as z:
        pre=z['pre'];a=z['a'];b=z['b'];ms=z['ms'];rad=z['rad']
        rep=int(z['rep']);seed=int(z['seed'])
    # Positive means the probe is farther in the original travel direction.
    axis=pre[0,0,40,3:5]-pre[0,0,5,3:5]
    axis/=np.linalg.norm(axis)
    lateral=np.array([axis[1],-axis[0]])
    j=list(rad).index(12)
    out=[]
    for l,m in enumerate(MODELS):
        for h,shift in enumerate(ms):
            r=np.vstack((pre[l,h],a[l,h,j,:1]))
            turn=np.argmax(r[:,3:5]@axis)
            assert abs(turn*2-100-(20-shift))<=2 and not np.any(r[:-1,6]>0)
            err=(r[:,:2]-r[:,3:5])*1000
            along=err@axis
            v=b[l,h,j,:,13:15]@axis*1000
            contact=a[l,h,j]
            offset=np.linalg.norm(err[-1])
            # The last two commands before the scoring window are frames 50 and 51.
            out.append(dict(seed=seed,rep=rep,model=m,start_ms=100+shift,
                gap_at_command=along[50],gap_at_turn=along[turn],gap_at_open=along[-1],
                travel_after_turn=along[-1]-along[turn],abs_lateral_at_open=abs(err[-1]@lateral),
                distance_at_open=offset,ff0=v[20],ff50=v[21],ff100=v[22],
                first50_same_direction=int(v[21]>0),peak_force=contact[:,6].max()))
    return out
def main():
    files=sorted((BASE/'raw').glob('i??_?.npz'))
    assert len(files)==210
    d=pd.DataFrame([row for f in files for row in trace(f)])
    d.to_csv(BASE/'trajectory.csv',index=False,float_format='%.10g')
    t=d[d.start_ms==100]
    print(t.groupby('model').median().round(3).T.to_string())
    print(t.groupby('model').first50_same_direction.sum())
    print(t.groupby('model').gap_at_open.agg(['min','max']))
    pieces=['gap_at_turn','travel_after_turn','gap_at_open','distance_at_open','abs_lateral_at_open']
    for name in ['KF','AB']:
        w=t.set_index(['seed','rep','model'])[pieces].unstack()
        delta=w.xs('BA',axis=1,level=1)-w.xs(name,axis=1,level=1)
        assert np.max(abs(delta.gap_at_open-delta.gap_at_turn-delta.travel_after_turn))<1.e-8
        byseed=delta.groupby('seed').mean()
        bands=np.quantile(boot(len(byseed))@byseed.values/len(byseed),[.025,.975],axis=0)
        print(name,pd.DataFrame([byseed.mean().values,*bands],columns=pieces).round(3).to_string())
    e=pd.read_csv(BASE/'episodes.csv')
    print('alignment failure',e.query("pre_error_mm>80").groupby('seed').rep.nunique())
    print('ignore if 80mm',e.query("pre_error_mm<=80 and radius==12 and start_ms==100").groupby('model').hit.agg(['count','mean','sum']))
    p=pivot(e)
    print('same positive',p[(p.BA==1)&(p.KF==0)&(p.AB==0)].groupby(level=['start_ms','radius']).size().unstack().fillna(0))
    print('outcomes at nominal',p.query('start_ms==100 and radius==12').value_counts())
    r=pivot(e,'strict')
    print('strict near', r.query('11<=radius<=13 and 90<=start_ms<=110').sum())
    print('monotonic violations',int((e.sort_values('radius').groupby(['seed','rep','model','start_ms']).hit.diff()<0).sum()))
if __name__=='__main__':main()
