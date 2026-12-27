"""Panda tracking a lateral visual reference. SI units. No access to the workpiece ground truth in control()."""
import numpy as np
import mujoco as mj
from pathlib import Path
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from functools import lru_cache
BASE=Path(__file__).resolve().parent
DT=.002; SUB=25; F=.05; T=(np.arange(3501)-500)*DT
q0=np.array([0.,-.28,0.,-2.35,0.,2.06,.78])
Rgoal=np.diag([1.,-1.,-1.])
def xml():
    if (BASE/"model.xml").exists():return (BASE/"model.xml").read_text()
    # All links already have an explicit inertia. Remove visual / collision meshes for this non-contact task.
    path=BASE/'robot.xml'
    if not path.exists():path=BASE.parent/'physics/_setup/lib/robosuite/models/assets/robots/panda/robot.xml'
    root=ET.parse(path).getroot()
    for tag in ['asset','contact','default','equality','tendon','sensor','keyframe']:
        for x in root.findall(tag):root.remove(x)
    for b in list(root.iter('body')):
        for child in list(b):
            if child.tag in ['geom','camera','site','light']:b.remove(child)
    ET.SubElement(root,'compiler',angle='radian')
    ET.SubElement(root,'option',timestep=str(DT),integrator='Euler')
    h=root.find('.//body[@name="right_hand"]')
    nozzle=ET.SubElement(h,'body',name='dispenser')
    ET.SubElement(nozzle,'inertial',pos='0 0 0.06',mass='0.15',diaginertia='0.0003 0.0003 0.00004')
    ET.SubElement(nozzle,'site',name='tip',pos='0 0 0.145',size='.0007')
    b=ET.SubElement(root.find('worldbody'),'body',name='fixture',mocap='true',pos='.49 0 .1')
    ET.SubElement(b,'geom',type='box',size='.13 .0675 .01',pos='0 0 -.01',contype='0',conaffinity='0')
    return ET.tostring(root,encoding='unicode')
@lru_cache(None)
def setup():
    m=mj.MjModel.from_xml_string(xml());d=mj.MjData(m)
    d.qpos[:]=q0;J=np.empty((6,7))
    for _ in range(100):
        mj.mj_forward(m,d); rot=d.site_xmat[0].reshape(3,3)
        e=np.r_[np.array([.37,0,.103])-d.site_xpos[0],Rotation.from_matrix(Rgoal@rot.T).as_rotvec()]
        if np.linalg.norm(e)<1.e-10:break
        mj.mj_jacSite(m,d,J[:3],J[3:],0)
        inc=J.T@np.linalg.solve(J@J.T+1e-6*np.eye(6),e)
        d.qpos[:]+=inc/max(1.,np.max(abs(inc))/.17)
    assert np.linalg.norm(e)<1.e-8
    assert np.all((d.qpos>m.jnt_range[:,0])&(d.qpos<m.jnt_range[:,1])),d.qpos
    return m,d.qpos.copy()
def control(pos,disp,gain=1.,kp=.32,rate=24.,ref=None,lag=0):
    """Visual feedback uses measured position and filtered displacement. ref sets mocap pose for rendering only."""
    m,qinit=setup(); d=mj.MjData(m);d.qpos[:]=qinit
    J=np.empty((6,7)); A=np.empty(6);B=np.eye(6)*1.e-7
    q=np.empty((len(T),7));tip=np.empty((len(T),3));tau=np.empty((len(T),7));cmd=np.empty(140)
    xplan=.4+.03*T
    for i in range(len(T)):
        if ref is not None: d.mocap_pos[0,1]=ref[i]
        mj.mj_step1(m,d)
        p=d.site_xpos[0];q[i]=d.qpos;tip[i]=p
        if i==len(T)-1:tau[i]=tau[i-1];break
        if i%SUB==0:
            j=i//SUB
            vy=(kp*(pos[max(0,j-lag)]-p[1])+gain*disp[j])/F
            cmd[j]=vy
        mj.mj_jacSite(m,d,J[:3],J[3:],0)
        V=J@d.qvel
        A[0]=1600*(xplan[i]-p[0])+80*(.03-V[0])
        A[1]=rate*(vy-V[1])
        A[2]=1600*(.103-p[2])-80*V[2]
        R=d.site_xmat[0].reshape(3,3)
        A[3]=800*(R[2,1]-R[1,2])-80*V[3]
        A[4]=800*(R[2,0]+R[0,2])-80*V[4]
        A[5]=800*(-R[0,1]-R[1,0])-80*V[5]
        # Damped Jacobian inverse. Add joint damping only in the redundant direction.
        b=-5*d.qvel
        w=J.T@np.linalg.solve(J@J.T+B,A-J@b)+b
        mj.mj_mulM(m,d,d.ctrl,w)
        d.ctrl[:]+=d.qfrc_bias-d.qfrc_passive
        tau[i]=d.ctrl
        mj.mj_step2(m,d)
    assert np.all(np.isfinite(tip))
    return dict(t=T,q=q,tip=tip,tau=tau,cmd=cmd)
if __name__=='__main__':
 import time
 print(setup()[1])
 a=.01*np.sin(T*4)
 s=time.time();r=control(a[::25],np.diff(a[::25],prepend=a[0]),ref=a)
 print(time.time()-s,r['tip'][::500],abs(r['tau']).max(axis=0),np.max(abs(r['tip'][500:,2]-.103)))
 np.savez_compressed('out/sample.npz',**r,board_y=a)
