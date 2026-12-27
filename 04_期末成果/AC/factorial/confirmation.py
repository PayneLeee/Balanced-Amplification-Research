"""Combine both locked plans. Re-use an episode only if all controller and trajectory settings coincide."""
from design import *
keys=['period','hz','cap']
if __name__=='__main__':
    active=pd.read_csv('confirm_locked.csv')[keys].drop_duplicates()
    other=active.merge(pd.read_csv("alternative_locks.csv"),on=keys)
    assert len(other)==10
    other.to_csv('sensitivity_locked.csv',index=False)
    jobs(other,'sensitivity',list(range(30,40)))
    batches=json.load(open('confirm.json')); alt=json.load(open('sensitivity.json'))
    mapping=[]
    for primary,second in zip(batches,alt):
        for spec in second:
            assert len(spec['caps'])==1
            matches=[q for q in primary if all(spec[k]==q[k] for k in ('init','period','hz','offset','model','Kp','Kv','condition','frames'))]
            if not matches:
                new=spec.copy();new['key']=new['key'].replace('sensitivity_','alt_')
                primary.append(new)
            else:new=matches[0]
            mapping.append(dict(key=new['key'],alt_key=spec['key'],alt_cap=spec['caps'][0]))
    pd.DataFrame(mapping).to_csv('reuse.csv',index=False)
    Path('both.json').write_text(json.dumps(batches,indent=1))
    print('joint physical batches',[len(t) for t in batches])
