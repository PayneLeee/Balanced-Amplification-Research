from study import *
s=int(Path('examples/side.txt').read_text())
p=job(s,'line',40,'image')
p.aim=AIM*rot(np.pi/2)
a=sim(p,'BA16',save='examples/same_fixed_BA16.npz')
f=pd.read_csv('results/trials_line_40_image.csv')
assert np.isclose(f.query("seed==@s and rule=='fixed' and az==90 and name=='BA16'").iloc[0].rmse,a['rmse'])
