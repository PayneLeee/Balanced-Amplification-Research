"""Action-only re-render. Unhide the probe and disk for viewers. Validate every recorded physics step."""
from run import *
import subprocess
out=root/'render';out.mkdir(exist_ok=True)
seed=6
R=None
try:
    for launch in [60,57,50,51]:
        for model in ['Linear','KF','AB','EMA']:
            code=f'fixed_{seed}_{model}_{launch}'
            z=np.load(root/'raw'/(code+'.npz'))
            env=verify_env.DynamicEnv(init=seed,speed=.14,phase_seconds=6.,camera_size=128,period=1.)
            sim=env.raw.sim
            M,D=sim.model._model,sim.data._data
            ids=[M.geom(n).id for n in ('probe','disk','shaft','stem')]
            M.geom_rgba[ids,3]=1
            if R is None:
                R=mujoco.Renderer(M,height=400,width=400)
                cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam)
                cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                cam.azimuth=-15;cam.elevation=-18;cam.distance=.235
            center=z['a'][(launch-48)*25+60,3:6]
            cam.lookat[:]=center+[0,0,.009]
            step=sim.step;idx=0;errors=[];rows=[]
            vid=subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','400x400','-r','25','-i','-','-c:v','libx264','-crf','13','-threads','2','-preset','veryfast','-pix_fmt','yuv420p',str(out/(code+'.mp4'))],stdin=subprocess.PIPE)
            def watch(*args,**kwargs):
                global idx
                val=step(*args,**kwargs)
                if idx>=1200:
                    a=z['a'][idx-1200]
                    errors.append(abs(a[:6]-D.geom_xpos[ids[:2]].reshape(-1)).max())
                t=(idx-launch*25)*2
                if -100<=t<=200 and t%4==0:
                    R.update_scene(D,camera=cam)
                    rgb=R.render()
                    vid.stdin.write(rgb.tobytes())
                    if t==124:cv2.imwrite(str(out/(code+'.jpg')),rgb[:,:,::-1])
                    rows.append(t)
                idx+=1
                return val
            sim.step=watch
            try:
                for b in z['b']:env.step(b[6:13])
            finally:
                sim.step=step
                vid.stdin.close()
                assert vid.wait()==0
            print(code,max(errors),len(rows))
            assert max(errors)<1e-7 and len(rows)==76
finally:
    if R is not None:R.close()
    if batch.Reuse.last:batch.Reuse.release()
