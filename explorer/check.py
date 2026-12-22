"""Audit the replay independently of the raw fields and local solver cache."""
import argparse
import base64
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

if __package__:
    from .portable import read, records
else:
    from portable import read, records

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def scores(a, first=0):
    fd, err = a[:2, first:].sum(axis=1, dtype=float)
    return 100 * np.sqrt(err / fd) if fd > 0 else None


def compare(key, s, results):
    for arm, row in s["controls"].items():
        tag = key + "__" + arm + "_17_"
        v = results[tag+"v"]
        l = results[tag+"l"]
        expected = [scores(v), scores(v, 50), scores(l), scores(l, 100), float(results[tag+"sec"])]
        np.testing.assert_allclose(row, expected, rtol=1.e-10)
        if arm == "jepa":
            actual = [s[k] for k in ("full", "late", "fullLine", "lateLine", "wall")]
            np.testing.assert_allclose(actual, expected, rtol=1.e-10)
            bins = [scores(v[:, b:b+10]) for b in range(0, 70, 10)]
            assert all(a == b or np.isclose(a, b) for a, b in zip(bins, s["bins"], strict=True))
            np.testing.assert_allclose(s["shares"], v[0].reshape(7, 10).sum(1) / v[0].sum() * 100)
    fd = float(results[key+"__fd_seconds"])
    assert (np.isnan(fd) and s["fd"] is None) or fd == s["fd"]


def verify(buf, s, row):
    # Verify the source, geology and sampled waveforms in browser storage order.
    assert len(buf) == 80*96*96 + 140*(4+39*48) + 2*(4+140*96) + 70*(4+2880) + 70*1440
    assert s["role"] == row["split"] and s["family"] == row["family"] and s["seed"] == 17
    ids = np.frombuffer(buf, "u1", 80*96*96).reshape(80, 96, 96)
    h = hashlib.sha256(ids)
    assert h.hexdigest() == row["map_sha256"] == s["mapHash"]
    assert base64.b64decode(s["preview"], validate=True) == ids[:,48,:].tobytes()
    for name in ("materials", "xyz", "hz", "force", "M"):
        h.update(np.asarray(s[name], dtype="<f8").tobytes())
    assert h.hexdigest() == row["input_sha256"]
    offset = ids.size
    for count, samples, stride in ((140, 39*48, 48), (2, 140*96, 96), (70, 2*1440, 2880)):
        peaks = np.frombuffer(buf, "<f4", count, offset)
        offset += peaks.nbytes
        delta = np.frombuffer(buf, "i1", count*samples, offset).reshape(-1, stride)
        q = np.cumsum(delta, axis=0, dtype="i1").reshape(count, samples)
        offset += q.nbytes
        assert np.isfinite(peaks).all() and peaks.min() >= 0
        assert np.array_equal(np.abs(q).max(axis=1), 127 * (peaks > 0))
        if count == 140:
            section = q.reshape(2,70,39,48).transpose(1,0,2,3)[:,:,::4,::4].astype(float)/127
            sectional_peak = peaks.reshape(2,70).T[:,:,None,None]
            observed = section*np.abs(section)*sectional_peak
        if count == 70:
            # Independent quantization scales, but the y=1536 m overlap is physical.
            plane = q.reshape(70,2,10,12,12)[:,:,:,6,:].astype(float)/127
            cube_peak = peaks[:,None,None,None]
            bound = (sectional_peak+cube_peak)/127 + 2.e-5 + np.abs(observed)*1.e-4
            assert np.all(np.abs(observed-plane*np.abs(plane)*cube_peak) <= bound)
        if count == 140 and "pair" in s:
            p = s["pair"]
            i = (p["probe"] // 64 - 1)*48 + 24
            a = q[:, i].astype(float) / 127
            obs = np.asarray(p["waves"]).reshape(-1)
            assert np.all(np.abs(obs - a*np.abs(a)*peaks) <= peaks/127 + 1.e-12)
    latent = np.frombuffer(buf, "u1", offset=offset).reshape(70, 1440)
    assert np.cumsum(latent, axis=0, dtype="u1").max() == 255
    assert set(s["controls"]) == {"jepa", "direct", "frozen", "isolated", "mute", "local-rock"}


def audit(path, subset=False, measurements=ROOT/"results/measurements.npz"):
    with (ROOT/"geology/manifest.csv").open() as f:
        rows = {r["case"]:r for r in csv.DictReader(f)}
    page, meta = read(path)
    shots = meta["shots"]
    if not subset:
        assert shots.keys() == rows.keys(), "Unexpected case list"
    for k, payload in records(path, page, meta):
        verify(gzip.decompress(base64.b64decode(payload, validate=True)), shots[k], rows[k])
    print(f"Verified {len(shots)} shots against the geology manifest and decoded all display buffers")
    if measurements.is_file():
        with np.load(measurements, allow_pickle=False) as results:
            for k, s in shots.items():
                compare(k, s, results)
        print("Verified per-shot controls, times, full and late errors against", measurements)
    else:
        print("Skipped score comparison, missing", measurements)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("page", type=Path, default=HERE/"Seismic-Explorer.html", nargs="?")
    p.add_argument("--subset", action="store_true", help="Allow an intentionally reduced export")
    args = p.parse_args()
    audit(args.page, args.subset)
