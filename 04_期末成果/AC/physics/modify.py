"""Generate instrumented copies from the archived 07b sources in this directory."""
from pathlib import Path
def edits(src, dest, items):
    code = Path(src).read_text()
    for old,new in items:
        assert code.count(old)==1,old
        code=code.replace(old,new)
    Path(dest).write_text(code)

edits('dynamic_env.py','verify_env.py',[
('import official_preview as r','''import official_preview as r
from functools import partial
# Only the explicitly rendered agentview is used. No unused camera observables.
r.OffScreenRenderEnv=partial(r.OffScreenRenderEnv,use_camera_obs=False)
base_offset=r.movable_offset
def path(motion,elapsed):
    if '_period' not in motion:return base_offset(motion,elapsed)
    # Constant speed lead-in to the common centre, then triangular motion.
    P=motion['_period']; s=motion['_speed']; mid=motion['_center']
    u=elapsed-mid/s
    d=elapsed*s if u<0 else mid+s*(P/2-abs((u+P/2)%(2*P)-P))
    return motion['_ax']*d
r.movable_offset=path'''),
('phase_seconds=0.,camera_size=256','phase_seconds=0.,camera_size=256,period=None'),
('        self.grounding_z=', '''        if period:
            mid=np.linalg.norm(axis)*.5
            self.target['motion'].update(_period=period,_speed=speed,_ax=self.axis_world,_center=mid)
            phase_seconds=mid/speed
        self.grounding_z=''')])
edits('servo7b.py','verify.py',[
('rev<=199','rev<=T-11'),
('        if t<WARM:xy=', '''        if t==0 or (t-WARM)%self.stride==self.offset:self.held=ff.copy()
        ff=self.held.copy()
        if t<WARM:xy='''),
('    from dynamic_env import DynamicEnv','''    global T
    T=spec.get("frames",210)
    from verify_env import DynamicEnv'''),
('phase_seconds=6.,camera_size=128','phase_seconds=6.,camera_size=128,period=spec.get("period")'),
('        front=MotionFrontend','''        controller.stride=20//spec.get('hz',20)
        controller.offset=spec.get('offset',0)
        front=MotionFrontend'''),
('range(211)','range(T+1)'),('if t==210','if t==T'),
("['servo7b.py','stage7b.py','dynamic_env.py'", "['verify.py','verify_env.py','official_preview.py'")])
