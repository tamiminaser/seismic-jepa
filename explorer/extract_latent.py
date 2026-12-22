"""Export true latent states and projected incoming message RMS for the graph view."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT / 'engine' if (ROOT / 'engine').is_dir() else ROOT
sys.path.insert(0, str(ENGINE / 'multiscale'))
from cases_multi import TEST, shot
from paths_e import CUT, Forecaster, forecast, inputs, model
from graph import DIRS, LINKS


def encode(a):
    """Quantize nonnegative magnitudes on a square-root scale for display."""
    peak = float(a.max())
    if not np.isfinite(a).all() or not peak > 0:
        raise ValueError('No usable latent activity')
    codes = np.rint(65535*np.sqrt(a.astype(float)/peak)).astype('<u2')
    np.testing.assert_allclose(a, peak*(codes.astype(float)/65535)**2, atol=peak/65534)
    return codes, peak


def main():
    f = Forecaster()
    net = model('jepa', 17)
    assert CUT == 60 and len(DIRS) == len(net.encoders) == 26
    out = {'directions': np.asarray(DIRS, dtype='i1')}
    for key in TEST:
        initial = inputs(f, shot(key), net.depth)
        steps = forecast(f, initial, net, n=100, return_state=True)
        # At each displayed time include the state from which the next update reads.
        # Only include steps ending inside the four-second physical record.
        count = int(np.floor(((3.20*initial[-1])-1.60)/.08 + 1.e-8))
        states = np.concatenate((initial[0][-1][None], steps[:count-1]), axis=0)
        assert states.shape == (count, 512, 224) and steps.shape[0] >= count
        rms = np.sqrt(np.mean(states.astype(float)**2, axis=-1))
        # Encode each source state once per direction, then apply the graph's
        # own neighbor index arrays. Sentinel 512 denotes an off-grid sender.
        msgs = np.empty((count, 512, 26))
        for i,(e, link) in enumerate(zip(net.encoders, LINKS)):
            v = states @ e
            ns = np.sqrt(np.mean(v.astype(float)**2, axis=-1))
            msgs[:,:,i] = np.pad(ns, ((0,0),(0,1)))[:,link]
            assert e.shape == (224, 112 if i < 6 else 24)
            assert np.all(msgs[:,link==512,i] == 0)
        # Cross-check the actual update input features at the handoff.
        obs = net.features(initial[0], initial[3])
        start = 224
        for i,e in enumerate(net.encoders):
            stop = start+e.shape[1]
            measured = np.sqrt(np.mean(obs[:,start:stop].astype(float)**2, axis=1))
            np.testing.assert_allclose(measured, msgs[0,:,i], rtol=2e-5, atol=1e-9)
            start=stop
        assert obs.shape == (512,2608) and start == 1376
        out[key+'_state'], out[key+'_state_peak'] = encode(rms)
        out[key+'_messages'], out[key+'_messages_peak'] = encode(msgs)
        print(f'{key} · {count} graph inputs · {count*512:,} local states verified',flush=True)
    np.savez_compressed(HERE/'latent.npz', **out)


if __name__ == '__main__':
    main()
