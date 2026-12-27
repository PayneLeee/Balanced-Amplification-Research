import batch,verify_env,numpy as np
from robosuite.utils.binding_utils import MjSim
orig=MjSim.from_xml_string
def see(xml):
    import xml.etree.ElementTree as et
    root=et.fromstring(xml)
    for x in root.iter('body'):
        if 'platform' in x.get('name','') or any(y.get('name','').endswith('grip_site') for y in x.findall('site')):print(x.attrib,[y.attrib for y in x.findall('site')][:1])
    return orig(xml)
MjSim.from_xml_string=staticmethod(see)
e=verify_env.DynamicEnv(init=10,speed=.14,phase_seconds=6.,camera_size=128,period=1)
print(e.target.keys(),e.target.get('carrier_type'),e.target.get('platform'),e.target_body,e.axis_world,e.position(),e.proprio(),e.phase_seconds)
sim=e.raw.sim
for i in range(sim.model.nbody):
    name=sim.model.body_id2name(i) or ''
    if 'platform' in name or 'eef' in name:print(name,sim.data.body_xpos[i],sim.data.body_xmat[i])
for i in range(61):
    if e.reversal or i>=47:print(i,e.position(),e.reversal)
    e.step(e.hold())
batch.Reuse.release()
