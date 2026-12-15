"""从包根目录运行 python reproduce.py。除 --full 外不重跑相图和长正弦校验。"""
from pathlib import Path
import os, subprocess,sys
R=Path(__file__).resolve().parent
S=R/'02_核心代码与复现'
O=R/'results'
O.mkdir(exist_ok=True)
os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
def cmd(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True,cwd=R)
def run(pattern,*args):
    cmd(next(S.glob(pattern)),*args)
cmd('-m','unittest','discover','-s','tests','-v')
cmd('analysis/analyze.py')
cmd('analysis/figures.py')
run('exp02*/run_quadrant2*.py','--outdir',O)
run('exp02*/run_quadrant1*.py','--outdir',O)
run('exp02*/run_nonlinear*.py','--outdir',O)
run('exp03a*/run_gate*.py','--outdir',O)
run('exp03a*/run_cont*.py','--audit-only')
run('exp03b*/calibrate*.py')
run('exp03b*/analyze*.py')
sys.path.insert(0,str(R/'analysis'))
import equivalence
equivalence.check_models()
if '--full' in sys.argv:
    run('exp01*/run_ei*.py','--outdir',O)
    run('exp01*/run_bode*.py','--outdir',O)
print('课程版复核通过。未运行视频检测或机器人仿真。')
