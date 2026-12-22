"""Re-run every frozen forecast and compare signed 3D residuals to the archived frame norms."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine/multiscale'))
from paths_e import OUT, ARMS, SEEDS, Forecaster, inputs, model, forecast
from cases_multi import TEST, shot
from prior import load_fd, energy


def close(actual, expected, name):
    delta = np.linalg.norm(actual - expected)/max(np.linalg.norm(expected), 1e-25)
    if not np.isfinite(delta) or delta > 1e-4:
        raise ValueError(f"{name}: relative discrepancy {delta}")
    return delta


def main():
    net = Forecaster()
    models = {(arm, seed): model(arm, seed) for arm in ARMS for seed in SEEDS}
    worst = 0.
    with np.load(OUT/'observations.npz', allow_pickle=False) as z:
        for case in TEST:
            # The fitted source map is independent of the control and the training seed.
            initial = inputs(net, shot(case), 4)
            fd = load_fd(case, 'vol')
            line = load_fd(case, 'line')
            close(line, z[case+'_reference'], case)
            for (arm, seed), transition in models.items():
                tag = f'{case}_{arm}_{seed}_'
                u, g = forecast(net, initial, transition, n=100)
                for field, truth, pred in [('vol', fd, u), ('line', line, g)]:
                    scores = energy(truth, pred)
                    for row, expected in zip(scores, z[tag+field], strict=True):
                        worst = max(worst, close(row, expected, tag+field))
                close(u[89,:,24,:,2], z[tag+'section'], tag+'section')
                close(g, z[tag+'gather'], tag+'gather')
                del u, g
            print(case, 'verified',len(models),'forecasts',flush=True)
    print('Verified', len(TEST)*len(models),'forecasts. Max relative norm-vector discrepancy',worst)


if __name__ == '__main__':
    main()
