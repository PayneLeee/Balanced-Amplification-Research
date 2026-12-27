"""Verify task specification and execute one mocked control loop per cell."""
import contextlib,io
import inspect,itertools,sys,json,tempfile
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
root=base.parents[1]/'project/平衡放大/experiments/closedloop_mt_feedforward_v2'
sys.path.insert(0,str(root))
import feedforward_loop_tests as mock
from run_episode import run_episode
tasks=json.loads((base/'phase_tasks.json').read_text())
assert len(tasks)==240
assert {(t['seed'],t['phase_seconds'],t['mode'])for t in tasks}==set(itertools.product([*range(10,20),*range(40,50)],[4.5,5.,5.5,6.],['BA-FF','IIR2-FF','No-FF']))
for task in tasks:inspect.signature(run_episode).bind(**task)
class CheckEnv(mock.Env):
 def __init__(self,seed,speed,phase_seconds):
  assert (seed,speed,phase_seconds)==(t['seed'],t['speed'],t['phase_seconds'])
  super().__init__(seed,speed,phase_seconds)
proof=[]
with tempfile.TemporaryDirectory() as tmp:
 for t in tasks:
  if t['seed']!=10:continue
  deps=mock.dependencies();deps['DynamicEnv']=CheckEnv
  with contextlib.redirect_stdout(io.StringIO()):result=run_episode(**dict(t,outdir=tmp),_test_dependencies=deps)
  assert result['phase_seconds']==t['phase_seconds'] and result['steps']==400 and result['hold_steps']==0
  with np.load(Path(tmp)/(result['key']+'.npz')) as a:
   assert np.array_equal(a['action'][:,2:],a['action_pi'][:,2:])
  proof.append(result['key'])
assert len(set(proof))==12
(base/'dry_run.json').write_text(json.dumps(dict(mock_only=True,real_rollouts=0,planned_tasks=240,passed=proof),indent=2))
print('12 test cells passed. No real simulation.')
