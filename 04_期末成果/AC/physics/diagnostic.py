"""Post-pilot diagnostic only. Replay specific failures with a 40 mm jump gate."""
from additional import cross
import batch,types,pathlib
text=pathlib.Path('verify.py').read_text()
assert text.count('>.030')==1
code=text.replace('>.030','>.040').replace("['verify.py','verify_env.py'","['diagnostic.py','verify.py','verify_env.py'")
v=types.ModuleType('probe40')
exec(compile(code,'probe40','exec'),v.__dict__)
batch.verify=v
def pairs():
    for m in ['BA','IIR2_scaled','FNA']:
        yield dict(batch.base,init=10,model=m,key='diag4_'+m,period=4,frames=350,jump_mm=40)
    for s in cross(0):
        yield dict(s,key='diag2_'+s['model'],jump_mm=40)
if __name__=='__main__':batch.run(pairs())
