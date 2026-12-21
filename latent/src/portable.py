"""Fit and audit the reduced-grid comparator. No evaluation shot enters the fit."""
import argparse
import itertools
import json
import subprocess
import time

import numpy as np
from cases import TEST, TRAIN, WORK, OUT

FIT_IDS = ("T1", "T2")
PROBES = {
    "base": (0., 0., 0.),
    "beta": (1., 0., 0.),
    "center": (0., .5, 0.),
    "shear": (0., 0., .5),
}
METRICS = {"line": (140, 96), "volume": (70, 39*48*48*3)}
MODES = ("base", "fitted")
WEIGHTS = OUT/"portable.txt"
REPORT = OUT/"portable.json"
PROOF = OUT/"portable.npz"


def run(key, name, weights):
    dest = WORK/key
    if not (dest/"ok").is_file():
        raise RuntimeError(f"Missing completed reference for {key}. Run cases.py first.")
    print(time.strftime("%H:%M:%S"), key, name, flush=True)
    cmd = [WORK/"portable", f"portable-{name}", *map(str, weights)]
    subprocess.run(cmd, cwd=dest, check=True, stdout=subprocess.DEVNULL)


def read(key, name, metric):
    suffix = "line" if metric == "line" else "vol"
    path = f"{metric}.f32" if name == "ref" else f"portable-{name}.{suffix}"
    data = np.memmap(WORK/key/path, dtype="<f4", mode="r").reshape(METRICS[metric])
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite field {key} {path}")
    return data


def statistics(key, metric):
    """Augmented Gram matrix of residual and three independent sensitivities."""
    reference, *probes = [read(key, name, metric) for name in ("ref", *PROBES)]
    energy = np.zeros(len(reference))
    gram = np.zeros((len(reference), 4, 4))
    for j, target in enumerate(reference):
        truth = target.astype(float)
        energy[j] = np.dot(truth, truth)
        base = probes[0][j].astype(float)
        x = np.stack((base-truth, probes[1][j]-base,
                      (probes[2][j]-base)/.5, (probes[3][j]-base)/.5))
        gram[j] = x@x.T
    start = len(reference)*4//7
    return np.stack([gram[i:].sum(axis=0)/energy[i:].sum() for i in (0, start)])


def solve(gram):
    """Constrained ridge by enumerating the faces of a three-dimensional box."""
    avg = gram.mean(axis=(0, 1, 2))
    h = avg[1:, 1:]
    ridge = .01*np.trace(h)/3
    h = h + ridge*np.eye(3)
    g = avg[1:, 0]
    lo, hi = np.array([-1.,0.,0.]), np.ones(3)
    candidates = []
    for face in itertools.product((-1,0,1), repeat=3):
        face = np.array(face)
        x = np.where(face < 0, lo, np.where(face > 0, hi, 0.))
        free = face == 0
        if free.any():
            x[free] = np.linalg.solve(h[np.ix_(free, free)], -(g+h@x)[free])
        if (x>=lo).all() and (x<=hi).all():
            candidates.append((float(x@h@x+2*g@x), x))
    return min(candidates, key=lambda item:item[0])[1], float(ridge)


def fit():
    if not set(FIT_IDS) <= set(TRAIN) or set(FIT_IDS) & set(TEST):
        raise ValueError("Invalid training split")
    for key in FIT_IDS:
        for name, weights in PROBES.items():
            run(key, name, weights)
    grams = np.array([[statistics(key, metric) for metric in METRICS] for key in FIT_IDS])
    weights, ridge = solve(grams)
    np.save(WORK/"portable_grams.npy", grams)
    np.savetxt(WEIGHTS, weights, fmt="%.17g")
    print("Coefficients", weights, "penalty", ridge, flush=True)
    for key in FIT_IDS:
        run(key, "fitted", weights)


def evaluate():
    weights = np.loadtxt(WEIGHTS)
    for key in TEST:
        run(key, "base", PROBES["base"])
        run(key, "fitted", weights)


def energies(ref, a, b):
    """Double precision time-indexed sufficient statistics for relative errors."""
    values = []
    for x,y,z in zip(ref,a,b,strict=True):
        x = x.astype(float)
        residuals = np.stack((x,y-x,z-x))
        values.append(np.einsum("ij,ij->i", residuals, residuals))
    return np.array(values)


def measure():
    saved = {"grams": np.load(WORK/"portable_grams.npy")}
    for key in (*FIT_IDS, *TEST):
        for metric in METRICS:
            arrays = [read(key, name, metric) for name in ("ref", *MODES)]
            saved[f"{key}_{metric}"] = energies(*arrays)
            if metric == "line":
                saved[f"{key}_gathers"] = np.stack(arrays)
    return saved


def summarize(data):
    grams = data["grams"]
    assert grams.shape == (2,2,2,4,4) and np.isfinite(grams).all()
    weights, ridge = solve(grams)
    np.testing.assert_allclose(weights, np.loadtxt(WEIGHTS), atol=1e-8)
    results = {}
    for key in (*FIT_IDS, *TEST):
        scores = {}
        for metric, shape in METRICS.items():
            sums = data[f"{key}_{metric}"]
            assert sums.shape == (shape[0],3) and (sums>=0).all() and np.isfinite(sums).all()
            if metric == "line":
                np.testing.assert_allclose(sums, energies(*data[f"{key}_gathers"]), rtol=1e-11)
            for suffix, start in (("full", 0), ("late", len(sums)*4//7)):
                totals = sums[start:].sum(axis=0)
                score = np.sqrt(totals[1:]/totals[0])
                scores[f"{metric}_{suffix}"] = dict(zip(MODES, score.tolist()))
                if key in FIT_IDS:
                    np.testing.assert_allclose(score[0]**2, grams[FIT_IDS.index(key),list(METRICS).index(metric),
                                                                int(suffix=="late"),0,0], rtol=1e-8)
        results[key] = scores
    medians = {}
    for metric in results[TEST[0]]:
        a,b = np.array([[results[k][metric][m] for k in TEST] for m in MODES])
        medians[metric] = dict(base=float(np.median(a)), fitted=float(np.median(b)),
                               wins=int(np.count_nonzero(b<a)),
                               median_paired_reduction=float(np.median(1-b/a)))
    return dict(training=list(FIT_IDS), evaluation=TEST, weights=weights.tolist(), ridge=ridge,
                units="Relative L2 fractions. Full (-0.8, 2.0] s. Late (0.8, 2.0] s.",
                line_dt_s=.02, volume_dt_s=.04, geometry="69 by 69 by 96 padded, 64 by 64 by 32 m",
                cases=results, medians=medians)


def audit():
    if not __debug__:
        raise SystemExit("Enable Python assertions to run the portable audit.")
    with np.load(PROOF) as arrays:
        metrics = summarize(arrays)
        with np.load(OUT.parents[1]/"scale/results/lines.npz") as archive:
            for key in TEST:
                np.testing.assert_allclose(arrays[f"{key}_gathers"][0,81::2],archive[key+"_reference"],
                                           rtol=1e-5, atol=1e-6)
    previous = json.loads(REPORT.read_text())
    for k in ("training", "evaluation", "units", "line_dt_s", "volume_dt_s", "geometry"):
        assert previous[k] == metrics[k]
    for k in ("weights", "ridge"):
        np.testing.assert_allclose(previous[k], metrics[k], atol=1e-10)
    for group in ("cases", "medians"):
        for key, rec in metrics[group].items():
            for k, v in rec.items():
                if isinstance(v,dict):
                    for m,s in v.items():
                        np.testing.assert_allclose(s,previous[group][key][k][m],rtol=1e-9)
                else:
                    np.testing.assert_allclose(v, previous[group][key][k], rtol=1e-9)
    print("Portable comparator verified", metrics["medians"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check archived data without simulating waves")
    parser.add_argument("--collect", action="store_true", help="Reuse complete raw predictions")
    args = parser.parse_args()
    if not args.check:
        if not args.collect:
            fit()
            evaluate()
        data = measure()
        report = summarize(data)
        np.savez_compressed(PROOF, **data)
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    audit()
