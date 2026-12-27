"""Verify all registered frames against a saved gluing trial."""
from render import Path, json, np, mj, scene, trace, Image
import argparse

def check(root, trial, include_gains=False, timing=False, rate=False):
    trajectory = root/'out'/('high' if rate else 'timing' if timing else 'test')
    baseline = np.load(trajectory/f'{trial}_BA.npz')
    model = scene(864,624,True,.0015)
    data = mj.MjData(model)
    ref = np.asarray(baseline['board_y'])
    times = np.asarray(baseline['t'])
    start = int(np.searchsorted(times, 0))
    if rate:
        groups = {f'{phase}_{method}': ('low_' if phase=='slow' else '')+method
                  for phase in ['fast','slow'] for method in ['EMA','BA','IIR2']}
        groups['wide']='BA'
        folder_base = root/'clips'/'rate'
    elif timing:
        groups = {f'{phase}_{method}': ('ret_' if phase=='tuned' else '')+method
                  for phase in ['frozen','tuned'] for method in ['EMA','BA','IIR2']}
        folder_base = root/'clips'/'async'
    else:
        groups = {name:('BA' if name=='wide' else name) for name in
                  ['wide', 'BA', 'EMA', 'IIR2'] + (['b08','b12'] if include_gains else [])}
        folder_base = root/'clips'
    for name,source in groups.items():
        folder = folder_base/name
        size = (1920,1080) if name=='wide' else (864,624)
        records = json.loads((folder/'frames.json').read_text())
        assert len(records)==181
        assert sorted(p.name for p in folder.glob('*.jpg'))==[f'{j:04d}.jpg' for j in range(181)]
        src_folder = trajectory.parent if name in ('b08','b12') else trajectory
        tfile = np.load(src_folder/f'{trial}_{source}.npz')
        assert int(tfile['lag'])==int(timing or rate)
        assert np.array_equal(tfile['board_y'],ref)
        assert np.array_equal(tfile['t'],times)
        tips = np.asarray(tfile['tip'])
        if rate and (folder_base/'data.json').exists():
            meta=json.loads((folder_base/'data.json').read_text())
            assert meta['seed']==trial
            key = 'fast_BA' if name=='wide' else name
            quant = np.interp(.4+(np.arange(1800)+.5)*.0001, tips[start:,0],
                              1000*(tips[start:,1]-ref[start:]))
            assert np.max(abs(quant-meta[key]['err']))<1e-7
            assert np.isclose(100*np.mean(abs(quant)<=1.5),meta[key]['cover'])
        fk = []
        for j,row in enumerate(tfile['q']):
            data.qpos[:]=row
            data.mocap_pos[0]=[.49,ref[j],0]
            mj.mj_forward(model,data)
            fk.append(np.linalg.norm(data.site('tip_exact').xpos-tips[j]))
        assert max(fk)<1e-9
        worst=0.
        for j,row in enumerate(records):
            with Image.open(folder/f'{j:04d}.jpg') as im:
                assert im.size==size
                im.load()
            k=row['k']
            assert j==row['frame'] and k==np.argmin(abs(times-j/30))
            assert row['time_s']==times[k] and row['fk_m']<1e-9
            path,err=trace(tips,ref,start,k)
            assert len(path)==row['segments']
            back=np.interp(tips[start:k+1,0],path[:,0],path[:,1])-ref[k]
            true=tips[start:k+1,1]-ref[start:k+1]
            delta=float(np.max(abs(back-true)))
            assert delta<=2e-6 and abs(err-delta)<1e-12
            assert np.allclose(path[-1,:2],tips[k,:2],atol=1e-10)
            worst=max(worst,delta)
        print(name, size, len(records), 'frames, FK (m)', max(fk),
              'path display error (mm)',round(worst*1000,7),
              'tip lateral range (mm)',np.round([1000*true.min(),1000*true.max()],4))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('trial',type=int)
    ap.add_argument('--include-gains', action='store_true')
    study = ap.add_mutually_exclusive_group()
    study.add_argument('--timing', action='store_true')
    study.add_argument('--rate', action='store_true')
    opts=ap.parse_args()
    check(Path(__file__).resolve().parents[1],opts.trial,opts.include_gains,opts.timing,opts.rate)
