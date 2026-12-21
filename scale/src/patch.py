"""A 384 x 384 x 640 m shallow window of R1 at the historical source frequencies."""
import json
from run import *
def simulate():
    for f in [16,12]:
        for r in (1,2):
            out=work/f'patch{f}-{r}'
            out.mkdir(exist_ok=True)
            a=earth(SHOTS['R1'],r,True)
            # The under-resolved 8 m control samples exactly the same categorical model as the 4 m grid.
            if r==2:assert np.array_equal(a[::2,::2,::2],earth(SHOTS['R1'],1,True))
            a.tofile(out/'rock.bin')
            (out/'case.txt').write_text(f'{r} 20 24 20 {f} z\n'+'\n'.join(' '.join(map(str,t[1:])) for t in ROCK)+'\n')
            print(f,8/r,time.strftime('%H:%M:%S'),np.unique(a),flush=True)
            sp.run([str(work/'patch')],cwd=out,check=True)
def report():
    record={}
    report_data = dict(spacing_m=[8, 4], dt_ms=[0.625, 0.3125], receiver_count=48,
                       output_interval_ms=5, windows_ms={'full':[0, 300], 'late':[130, 300]},
                       relative_l2={})
    for f in [12,16]:
        x,y=[np.fromfile(work/f'patch{f}-{r}'/'patch.bin',dtype='f').reshape(61,48) for r in [1,2]]
        if not np.isfinite([x, y]).all():
            raise ValueError(f'Nonfinite {f} Hz patch gather')
        metrics = report_data['relative_l2'][str(f)] = {}
        for name,s in [('full',0),('late',26)]:
            ref = y[s:].astype(float)
            if np.linalg.norm(ref) == 0:
                raise ValueError(f'Zero-energy {f} Hz reference in {name} window')
            metrics[name] = float(np.linalg.norm(x[s:] - ref) / np.linalg.norm(ref))
            print(f, name, metrics[name])
        record[f'coarse{f}']=x;record[f'fine{f}']=y
    np.savez_compressed(ROOT/'results/patch.npz',**record)
    (ROOT/'results/patch.json').write_text(json.dumps(report_data, indent=2, allow_nan=False) + '\n')
if __name__=='__main__':
    simulate(); report()
