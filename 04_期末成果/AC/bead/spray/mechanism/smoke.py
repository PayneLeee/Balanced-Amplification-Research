from mechanism.probe import *
from mechanism import glue_fit as glue
import sys
sys.path.insert(0,str(M/'spin_fit'))
import fit
def verify(frame,db):
    db=db.query('seed==10100').set_index(['kind','name']).sort_index()
    tst=frame.set_index(['kind','name']).sort_index()
    assert db.index.equals(tst.index)
    np.testing.assert_allclose(db[['rmse','jerk500']],tst[['rmse','jerk500']],rtol=1.e-5)
    print('Checked',len(db),'conditions')
if __name__=='__main__':
    par=pd.read_csv(M/'dev_params.csv').set_index('name')[['b','gain']].T.to_dict('list')
    avg=pd.read_csv(M/'dev_extra.csv').values
    rows,e,t=trial((19253,par,avg))
    lhs=pd.DataFrame(rows).set_index('name').sort_index()
    rhs=pd.read_csv(M/'pieces.csv').query('seed==19253').set_index('name').sort_index()
    np.testing.assert_allclose(lhs[['rmse','jerk','radial']],rhs[['rmse','jerk','radial']],rtol=1.e-6)
    print('Spray',len(lhs),e)
    p=pd.read_csv(M/'glue_params.csv')
    sample=[x for k in glue.scenes for x in glue.test((k,10100,p[p.kind==k].to_dict('records')))]
    verify(pd.DataFrame(sample),pd.read_csv(M/'glue_test.csv'))
    p=pd.read_csv(M/'spin_fit/params.csv')
    config={(u.kind,u.name):(u.b,u.z,u.ceiling,u.gain) for u in p.itertuples()}
    verify(pd.DataFrame(fit.test(10100,config)),pd.read_csv(M/'spin_fit/test.csv'))
