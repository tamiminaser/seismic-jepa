"""Mechanical tests using archived weights and source metadata only. No FD files."""
from dataclasses import replace

import numpy as np

from cases_mobile import InputShot, TEST, shot
from decoder import Library, Recurrent
from kernel import GROUP, orbit, vector


def check_split(design):
    """Measure spatial separation after horizontal symmetry augmentation."""
    samples = orbit(design)
    np.testing.assert_equal(samples.shape, (52 * len(GROUP), 7))
    for key in TEST:
        q = vector(shot(key))
        nearest = np.linalg.norm(samples[:, :3] - q[:3], axis=1).min()
        delta = abs(samples[:, 6] - q[6]).min() / 1700.
        if not (nearest > 0 and delta > 1.e-8):
            raise ValueError(f'{key} shares a site or velocity ratio with training')
        print(f'{key}  nearest site {nearest:6.2f} m  nearest Vp/Vs gap {delta:.5f}')


def synthetic():
    return InputShot('check', np.zeros((80, 96, 96), np.uint8),
                     np.tile([3060., 1700., 2300., 0., 0., 0.], (10, 1)),
                     (1504, 1728, 864), 1.72, np.array([0.2, -0.3, 0.5]),
                     np.zeros((3, 3)))


def check_dynamics(q):
    """Check each fitted recurrence independently of any spatial readout."""
    for arm in ('jepa', 'direct', 'dmd'):
        for seed in ((17,) if arm == 'dmd' else (17, 43, 83)):
            net = Recurrent(arm, seed=seed)
            radius = abs(np.linalg.eigvals(net.A)).max()
            codes, _, _ = net.code(q, 1000)
            tail = np.linalg.norm(codes[-100:]) / np.linalg.norm(codes[:100])
            if not (radius < 1 and tail < .001 and np.isfinite(codes).all()):
                raise ValueError(f'Failed decay check for {arm} seed {seed}')
            # For the unscaled clock, requesting more steps preserves the prefix.
            np.testing.assert_allclose(net.code(q, 40)[0], codes[:40], rtol=1.e-6, atol=1.e-8)
            np.testing.assert_array_equal(net.step(np.zeros(30), np.zeros(4)), np.zeros(30))
            print(f'{arm:6} {seed}  spectral radius {radius:.6f}  '
                  f'last/first 100 code norm at step 1000 {tail:.3g}')


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def check_source(lib, q):
    """Check end-to-end force superposition and x/y exchange on a synthetic shot."""
    net = Recurrent()
    a = np.array([0.3, 0.1, -0.2])
    x, y, z = q.xyz_m
    swapped = replace(q, xyz_m=(y, x, z), f=q.f[[1, 0, 2]])
    queries = [q, replace(q, f=a), replace(q, f=q.f-a), replace(q, f=np.zeros(3)), swapped]
    weights = lib.condition(queries)
    # Include the pulse peak, with a short record to limit memory use.
    def forecast(i):
        inp = queries[i]
        return net.predict(inp, lib.readout(inp, weights[:, i]), n=25)

    for field in forecast(3):
        np.testing.assert_array_equal(field, 0.)
    ref, one, two = (forecast(i) for i in range(3))
    errors = [relative(a+b, target) for a, b, target in zip(one, two, ref)]
    del one, two
    # Swapping axes rotates the receiver line out of the sampled orientation.
    # Compare only the vector volume for this symmetry.
    expected = ref[0].swapaxes(2, 3)[..., [1, 0, 2]]
    errors.append(relative(forecast(4)[0], expected))
    print('Force superposition (volume, line) and x/y exchange (volume) '
          + ', '.join(f'{r:.3g}' for r in errors))
    if not all(r < 1.e-4 for r in errors):
        raise ValueError('Source superposition or exchange failed')


if __name__ == '__main__':
    library = Library()
    check_split(library.design)
    source = synthetic()
    check_dynamics(source)
    check_source(library, source)
