"""Each worker owns one initial state. Copy the pre-policy MuJoCo state, never any policy frames."""
from pathlib import Path
import copy,json,os,sys,csv,time
import numpy as np
import verify,verify_env,frontend,mujoco
from velocity_feedforward import own_controller
from scipy.spatial import ConvexHull
import cv2
cv2.setNumThreads(1)
assert mujoco.__version__=='3.2.3'
base=json.load(open("reference.json"))["spec"]
seeds=[15,16,17,18,19,45,46,47,48,49]
Q2='Q2_Float64_Clean';Q3='Q3_Float64_Shake';Q4='Q4_Spiking_Shake'
def tasks(i):
    seed=seeds[i]
    for hz in [20,2,5,10]:
        for q in [Q4,Q2]:
            for model in ['BA','IIR2_scaled']:
                yield dict(base,init=seed,key=f'C{hz}_{q[:2]}_{model}_{seed}',model=model,condition=q,hz=hz,offset=i%(20//hz))
    seen=set()
    for b in [20,30,15,25,12]:
        for row in csv.DictReader(open('fine_locked.csv')):
            if row['objective']!='rmse' or int(row['budget'])!=b or row['regime']!=Q3:continue
            m=row['model'];kp=float(row['kp']);kv=float(row['kv'])
            if (m,kp,kv) in seen:continue
            seen.add((m,kp,kv))
            yield dict(base,init=seed,key=f'J{b}_Q3_{m}_{seed}',condition=Q3,model=m,Kp=kp,Kv=kv,budget=b)
def freq(i,p):
    seed=seeds[i]
    for m in ['BA','IIR2_scaled','FNA']:
        yield dict(base,init=seed,key=f'F{p}_Q2_{m}_{seed}',model=m,period=p,frames=350)
native=verify_env.DynamicEnv
class Reuse:
    last=None
    def __new__(cls,**kw):
        if cls.last!=kw:
            if cls.last is not None:cls.release()
            env=native(**kw)
            cls.last=kw;cls.env=env;cls.release=env.close;env.close=lambda:None
            cls.data=copy.copy(env.raw.sim.data._data)
            cls.state=copy.deepcopy({k:v for k,v in vars(env).items() if k not in ('raw','task','close')})
            cls.ori=own_controller(env).goal_ori.copy()
            cls.t=env.raw.env.timestep;cls.cur=env.raw.env.cur_time
        else:
            env=cls.env
            env.raw.sim.data._data=copy.copy(cls.data)
            vars(env).update(copy.deepcopy(cls.state))
            env.raw.env.timestep=cls.t;env.raw.env.cur_time=cls.cur;env.raw.env.done=False
            own_controller(env).goal_ori=cls.ori.copy()
        return env
verify_env.DynamicEnv=Reuse
# Perspective projection preserves the silhouette of a convex hull for vertices in front of the camera.
orig=frontend._local_vertices
hulls={}
def hull(model,i):
    if i not in hulls:
        v=orig(model,i)
        hulls[i]=v[ConvexHull(v).vertices] if len(v)>1000 and np.linalg.matrix_rank(v-v[0])==3 else v
    return hulls[i]
frontend._local_vertices=hull
def run(seq):
    for s in seq:
        if Path('runs',s['key'],'result.json').exists(): continue
        print('start',time.time(),s['key'],flush=True)
        verify.run(s)
    if Reuse.last is not None:Reuse.release()
if __name__=='__main__':
    i=int(sys.argv[1])
    if i==-1:run([dict(base,key='a1'),dict(base,key='a2')])
    elif len(sys.argv)>2:run(s for p in json.loads(sys.argv[2]) for s in freq(i,p))
    else:run(tasks(i))
