"""Post hoc lower bounds for the fixed 3D patch readouts on held-out volumes.

The final block plane has only one scored depth sample. Its observed
coordinates require a separate projection, without counting the padded copy.
No reference or projection is used by model.py or in checkpoint selection.
"""
from tokens import O, Z, WORK, pack, load, checkpoint, np, json, sys

def collect():
    moments = {}
    for k in Z:
        x = pack(load(WORK/k)[0])
        full = x[:, :-576].reshape(-1, 24).astype(float)
        bottom = x[:, -576:, :12].reshape(-1, 12).astype(float)
        moments[k+'_full'] = full.T @ full
        moments[k+'_bottom'] = bottom.T @ bottom
    np.savez(O/'reference_grams.npz', **moments)

def assess():
    summary = {}
    with np.load(O/'reference_grams.npz') as a, np.load(O/'measurements.npz') as b:
        scores = json.loads((O/'scores.json').read_text())['Z']
        for m in scores['medians']:
            D = checkpoint(m)[1].astype(float)
            rows = {}
            for k in Z:
                total = miss = 0.
                for region in ['full','bottom']:
                    g = a[k+'_'+region]
                    C = D[:, :len(g)]
                    residual = np.eye(len(g)) - np.linalg.pinv(C) @ C
                    total += np.trace(g)
                    miss += np.trace(residual @ g @ residual.T)
                ref, _, err = b[k+'_'+m+'_e'].sum(axis=(1,2))
                np.testing.assert_allclose(total, ref, rtol=1e-8)
                assert 0 <= miss <= err
                rows[k] = dict(floor=float(np.sqrt(miss/total)),
                               in_span=float(np.sqrt((err-miss)/total)),
                               fraction_in_span=float(1-miss/err))
            summary[m] = dict(rows=rows, medians={
                key:float(np.median([r[key] for r in rows.values()])) for key in rows[k]})
        # Any spatially shared linear generator of dimension r has at
        # least this much squared error on the complete blocks of that shot.
        # Relax the constraint and let the last depth plane fit exactly.
        bounds = {}
        for k in Z:
            full = a[k+'_full']
            total = np.trace(full) + np.trace(a[k+'_bottom'])
            eig = np.maximum(np.linalg.eigvalsh(full), 0.)
            bounds[k] = {str(r):float(np.sqrt(eig[:-r].sum()/total)) for r in range(1,25)}
        summary['optimal_per_shot_lower_bound'] = dict(rows=bounds,medians={
            str(r):float(np.median([v[str(r)] for v in bounds.values()])) for r in range(1,25)})
    return summary

if __name__ == '__main__':
    store = O/'projection.json'
    if '--collect' in sys.argv:
        collect()
        store.write_text(json.dumps(assess(), indent=2)+'\n')
    saved = json.loads(store.read_text())
    results = assess()
    for name, item in results.items():
        for k, v in item['rows'].items():
            for key, value in v.items():
                np.testing.assert_allclose(saved[name]['rows'][k][key],value)
        for key, value in item['medians'].items():
            np.testing.assert_allclose(saved[name]['medians'][key],value)
        print(name, item['medians'])
