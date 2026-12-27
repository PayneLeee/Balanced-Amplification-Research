from study import *
def generate():
    curves=[]
    for key,flow in np.load('optical_flow.npz').items():
        x=flow.astype(float);mean=x.mean(1)
        u=encode(x,512)
        y=reduced(mean,.072)
        base,_=full(u,.072);cap,d=full(u,.072,10.)
        half,_=full(.5*u,.072,10.)
        assert norm(half*2-y).max()<1e-10
        for j in range(len(x)):
            curves.append(dict(clip=key,frame=j+1,four_x=y[j,0],four_y=y[j,1],full_x=base[j,0],full_y=base[j,1],cap_x=cap[j,0],cap_y=cap[j,1],half_x=half[j,0]*2,half_y=half[j,1]*2,cap_error_px=norm(y[j]-cap[j]),clipped=int(d[j,1]>0)))
    save('clipping_traces.csv',curves)
    worst=max(curves,key=lambda r:r['cap_error_px'])
    print(worst)
if __name__=='__main__':generate()
