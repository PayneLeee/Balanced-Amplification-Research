import numpy as np,os,pathlib,json,sys
root=pathlib.Path(os.environ['B'])/'runs'
for path in sorted(pathlib.Path('runs').glob('*')):
 if not path.name.startswith(('a1','a2','v323_0','C20_')) or not (path/'result.json').exists() or path.name=='v323_0.5':continue
 s=json.load(open(path/'result.json'))['spec']
 x=np.load(path/'trajectory.npz');y=np.load(root/f"T_{s['condition']}_{s['model']}_s{s['init']}"/'trajectory.npz')
 keys=[k for k in y.files if not np.array_equal(y[k],x[k])]
 print(path.name,len(keys),round(np.max(abs(x['eef']-y['eef']))*1000,7),','.join(keys))
