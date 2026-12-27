"""Replay archived commands, without running the policy or changing the sample size."""
from fine import *
import subprocess
out=root/'replay';out.mkdir(exist_ok=True)
z=np.load(root/'raw/i07_0.npz')
R=None
try:
    for ms,radius in [(0,12),(20,11),(20,12),(20,13)]:
        for j,model in enumerate(MODELS):
            code=f'{ms}_{radius}_{model}'
            h=list(z['ms']).index(ms);r=list(z['rad']).index(radius)
            ref=np.r_[z['pre'][j,h],z['a'][j,h,r]]
            env=verify_env.DynamicEnv(init=7,speed=.14,phase_seconds=6.,camera_size=128,period=1.)
            sim=env.raw.sim
            M,D=sim.model._model,sim.data._data
            ids=[M.geom(n).id for n in ('probe','disk','shaft','stem')]
            M.geom_size[ids[1],0]=radius*.001
            M.geom_rgba[ids,3]=1
            if R is None:
                R=mujoco.Renderer(M,height=432,width=480)
                cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam)
                cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                cam.azimuth=-15;cam.elevation=-18;cam.distance=.159
            cam.lookat[:]=ref[105,3:6]+[0,0,.005]
            step=sim.step;idx=0;errors=[]
            vid=subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','480x432','-r','25','-i','-','-c:v','libx264','-crf','13','-threads','1','-preset','veryfast','-pix_fmt','yuv420p',str(out/(code+'.mp4'))],stdin=subprocess.PIPE)
            def watch(*args,**kwargs):
                global idx
                val=step(*args,**kwargs)
                if idx>=1200:
                    a=ref[idx-1200]
                    force=normal=0.
                    for ci in np.flatnonzero((D.contact.geom1==ids[0])|(D.contact.geom2==ids[0])):
                        co=D.contact[ci]
                        if ids[1] not in (co.geom1,co.geom2):continue
                        f=np.zeros(6);mujoco.mj_contactForce(M,D,ci,f)
                        force=float(f[0]);normal=abs(float(co.frame[2]))
                    errors.append(abs(a-np.r_[D.geom_xpos[ids[:2]].reshape(-1),force,normal]))
                if idx>=1250:
                    R.update_scene(D,camera=cam)
                    vid.stdin.write(R.render().tobytes())
                idx+=1
                return val
            sim.step=watch
            try:
                for t,act in enumerate(np.r_[z['warm'][:,6:13],z['b'][j,h,r,:,6:13]]):
                    if t==49:env.target['motion']['_advance']=ms/1000.
                    env.step(act)
            finally:
                sim.step=step
                vid.stdin.close();assert vid.wait()==0
            print('REPLAY',code,np.max(errors),idx)
            assert np.max(errors)<1e-7 and idx==1350
finally:
    if R is not None:R.close()
    if batch.Reuse.last:batch.Reuse.release()
