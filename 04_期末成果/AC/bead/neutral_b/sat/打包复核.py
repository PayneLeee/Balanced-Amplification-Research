from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np,json
root=Path('../../../../tmp/ba_modes/experiment')
a={}
for name in np.load(root/'control.npz').files:
 y=np.load(Path('../../../engineering/runs')/name/'trajectory.npz')
 a[name]=y['true_pixel']
 assert np.array_equal(y['U'],np.load(root/'control.npz')[name])
for name in np.load(root/'optical_flow.npz').files:
 a['video:'+name]=np.array(json.load(open(root.parents[1]/'ba_movies'/'raw'/(name+'.json')))['pos'])[:,0]
np.savez_compressed('centres.npz',**a)
with ZipFile('饱和方向回路_机制核验.zip','w',ZIP_DEFLATED) as z:
 for f in ['ring.c','sat.py','compare.py','verify.py','demo.csv','shape.csv','rotation.csv','actual.csv','scoretruth.csv','centres.npz','实验说明.md']:z.write(f)
 for f in ['optical_flow.npz','control.npz']:z.write(root/f,f)
 for f in ['real.py','scoretruth.py']:
    q=Path(f).read_text().replace("root=Path('../../../../tmp/ba_modes/experiment')","root=Path('.')")
    if f=='scoretruth.py':
      q=q.replace("runs=Path('../../../engineering/runs')","centres=np.load('centres.npz')").replace("gt=np.array(json.loads((root.parents[1]/'ba_movies'/'raw'/(name+'.json')).read_text())['pos'])[:,0]","gt=centres['video:'+name]").replace("a=np.load(runs/name/'trajectory.npz')","a={'U':r,'true_pixel':centres[name]}").replace("            assert np.allclose(U,a['U'])\n","")
    z.writestr(f,q)
with ZipFile('饱和方向回路_机制核验.zip') as z:assert z.testzip() is None
