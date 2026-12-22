"""Package the spatial explorer UI, lithology grid and original receiver signals."""
import base64
import json
import numpy as np

from cases import OUT, SHOTS, TEST
from earth import ROCK, earth


def bundle():
    ui = OUT.parent / 'ui'
    scores = json.loads((OUT / 'scores.json').read_text())
    cases = {}
    with np.load(OUT / 'measurements.npz') as signals:
        for key in sorted(TEST, key=lambda k: (k[0] != 'R', k[1])):
            spec = SHOTS[key]
            x, y, z, hz, kind = spec[4:]
            stats = scores['records'][key]['latent']
            rocks = earth(spec)[2::2, ::2, ::2]
            assert rocks.shape == (39, 48, 48)
            # All lithology and displacement samples share physical coordinates.
            cases[key] = dict(
                xyz=[32*x, 32*y, 32*z], source=kind, hz=hz,
                geology='Salt' if spec[0] else 'Faults' if spec[1] else 'Folds',
                rock=base64.b64encode(rocks.tobytes()).decode('ascii'),
                err=stats['volume'], lineErr=stats['line'],
                line=[signals[key+'_'+k].astype(float).ravel().tolist() for k in ('truth', 'latent')])
    # The downloadable page carries a time-lapse of R1, with original float32
    # values at the native 64 m observation spacing. No time interpolation.
    from explore import volume_pair
    preview = b''.join(field[19::5].tobytes() for field in volume_pair('R1'))
    assert len(preview) == 2 * 11 * 39 * 48 * 48 * 3 * 4
    with np.load(OUT/'spatial.npz') as spatial:
        for key, item in cases.items():
            residual, reference = spatial[key].sum(axis=1)
            item['componentErr'] = np.sqrt(residual/reference).tolist()
            item['componentRms'] = np.sqrt(reference/(70*39*48*48)).tolist()
    metadata = dict(rocks=[r[0] for r in ROCK], cases=cases)
    html = (ui/'explorer.html').read_text()
    for name in ('explorer.css', 'physics.js', 'volume.js', 'explorer.js'):
        html = html.replace('/*'+name+'*/', (ui/name).read_text())
    html = html.replace('/*records*/', json.dumps(metadata, separators=(',', ':'), allow_nan=False))
    html = html.replace('/*r1-preview*/', base64.b64encode(preview).decode('ascii'))
    path = OUT.parent/'Spatial-Explorer.html'
    path.write_text(html)
    print(f'{path.name} includes {len(cases)} receiver lines and lithology grids. '
          'Run python3 latent/src/explore.py for the complete wavefields.')


if __name__ == '__main__':
    bundle()
