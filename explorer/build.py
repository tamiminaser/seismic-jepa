"""Build the offline explorer from the recorded, layered 3D experiments."""
import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(env, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from geology import roster
from model import graph


def check(x, shape):
    a = np.asarray(x)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {shape}, got {a.shape}")
    return a


def relative(a, first=0):
    fd, err = a[:, first:].sum(axis=1, dtype=np.float64)
    return float(np.sqrt(err / fd) * 100) if fd > 0 else None


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def controls(path, vol_ss, line_ss):
    """Add matched comparisons only from a completed scoring pass."""
    if not path.is_file():
        return {}
    out = {}
    with np.load(path, allow_pickle=False) as results:
        for arm in ("jepa", "direct", "frozen", "isolated", "mute", "local-rock"):
            tag = f"{arm}_17_"
            v = check(results[tag+"v"], (3, 70))
            l = check(results[tag+"l"], (3, 140))
            np.testing.assert_array_equal(v[0], vol_ss[0])
            np.testing.assert_array_equal(l[0], line_ss[0])
            if arm == "jepa":
                np.testing.assert_array_equal(v[:2], vol_ss)
                np.testing.assert_array_equal(l[:2], line_ss)
            out[arm] = [relative(v[:2]), relative(v[:2], 50), relative(l[:2]),
                        relative(l[:2], 100), float(results[tag+"sec"])]
    return out


def delta(q, stride):
    """Lossless byte differences before gzip. The first row is a literal."""
    x = q.reshape(-1, stride)
    diff = x.copy()
    diff[1:] = x[1:] - x[:-1]
    np.testing.assert_array_equal(np.cumsum(diff, axis=0, dtype=x.dtype), x)
    return diff.tobytes()


def pack(data, stride):
    """Signed companding per image. Scores never use these quantized samples."""
    data = data.astype(np.float64)
    peak = np.abs(data).max(axis=(-2, -1), keepdims=True).astype("<f4")
    s = np.where(peak > 0, peak, 1.)
    q = np.rint(np.sign(data)*127*np.sqrt(np.abs(data)/s)).astype("i1")
    r = q.astype(float)/127
    decoded = r * np.abs(r) * s
    assert np.all(np.abs(data - decoded) <= s/127 + 1.e-12)
    error = np.sum((decoded-data)**2, axis=(-2, -1))
    norm = np.sum(data**2, axis=(-2, -1))
    return peak.tobytes()+delta(q, stride), float(100*np.sqrt(error.sum()/max(norm.sum(), 1.e-30)))


@lru_cache(maxsize=1)
def predictor():
    key = hashlib.sha256()
    for name in ("graph.py", "weights/jepa_17.npz"):
        key.update((ROOT/"model"/name).read_bytes())
    return graph.load("jepa", 17), key.digest()


def volume(q, path, section, vol_ss):
    """One actual vertical sample per graph block, taken at the first site.

    Check the full replay against the uncompressed study before subsampling.
    The optional local cache stores only the verified, decimated float32 values.
    """
    model, fingerprint = predictor()
    signature = hashlib.sha256(fingerprint + path.read_bytes()).hexdigest()
    cache = HERE/".runs/cubes"/(signature + ".npy")
    if cache.exists():
        samples = np.load(cache, allow_pickle=False)
    else:
        fd = np.memmap(path.with_name("fine.vol"), "<f4", "r", shape=(70,39,48,48,3))
        sim, _, _ = graph.predict(q, model)
        np.testing.assert_array_equal(section[0], fd[:,:,24,:,2])
        np.testing.assert_allclose(section[1], sim[:,:,24,:,2], atol=2.e-5, rtol=1.e-4)
        for b in range(0,70,10):
            u = fd[b:b+10].reshape(10,-1).astype(float)
            e = sim[b:b+10].reshape(10,-1).astype(float) - u
            sums = [np.einsum("ij,ij->i", a, a) for a in (u,e)]
            np.testing.assert_allclose(vol_ss[:,b:b+10], sums, rtol=1.e-4, atol=1.e-15)
        samples = np.stack([u[:,::4,::4,::4,2] for u in (fd, sim)], axis=1)
        cache.parent.mkdir(exist_ok=True, parents=True)
        np.save(cache, samples)
    check(samples, (70,2,10,12,12))
    np.testing.assert_allclose(samples[:,:,:,6,:], section.transpose(1,0,2,3)[:,:,::4,::4],
                               atol=2.e-5, rtol=1.e-4)
    # Both methods share the same peak for each time step, including off-plane motion.
    return pack(samples.reshape(70,2,1440), 2880)


def one(name, path):
    q = roster.shot(name)
    with np.load(path, allow_pickle=False) as z:
        role = str(z["role"])
        assert role == roster.role(name)
        assert int(z["seed"]) == 17
        assert float(z["hz"]) > 0
        for field, expected in (("ids", q.ids), ("xyz_m", q.xyz_m), ("hz", q.hz),
                                ("f", q.f), ("M", q.M), ("materials", q.table)):
            np.testing.assert_allclose(z[field], expected, atol=1.e-7, rtol=1.e-6)
        cut = check(z["section"], (2,70,39,48))
        gather = check(z["line"], (2,140,96))
        code = check(z["latent"], (70,10,12,12))
        assert code.min() >= 0 and code.max() > 0
        v = check(z["vol_ss"], (2,70)).astype(float)
        l = check(z["line_ss"], (2,140)).astype(float)
        assert v.min() >= 0 and l.min() >= 0
        np.testing.assert_allclose(relative(l), 100*np.linalg.norm(gather[0]-gather[1]) /
                                   np.linalg.norm(gather[0]), rtol=5.e-5)
        assert np.unique(q.ids).size > 1
        preview = encode(q.ids[:,48,:].astype("u1").tobytes())
        section, qerr = pack(cut, 48)
        line, lerr = pack(gather, 96)
        cube, cerr = volume(q, path, cut, v)
        strength = float(code.max())
        latent = delta(np.rint(255*np.sqrt(code.astype(float)/strength)).astype("u1"), 1440)
        packed = q.ids.astype("u1").tobytes()+section+line+cube+latent
        compressed = gzip.compress(packed, compresslevel=4, mtime=0)
        assert gzip.decompress(compressed) == packed
        fd_time = float(z["fd_seconds"])
        s = dict(family=str(z["family"]), role=role, seed=int(z["seed"]),
                 origin=str(z['origin']), controls=controls(path.with_name('scored.npz'), v, l),
                 xyz=[int(v) for v in q.xyz_m], hz=float(q.hz), force=q.f.tolist(), M=q.M.tolist(),
                 materials=q.table.tolist(), mapHash=hashlib.sha256(q.ids).hexdigest(),
                 preview=preview, hp=strength,
                 full=relative(v), late=relative(v,50), fullLine=relative(l), lateLine=relative(l,100),
                 bins=[relative(v[:,b:b+10]) for b in range(0,70,10)],
                 shares=(v[0].reshape(7,10).sum(axis=1)/v[0].sum()*100).tolist(),
                 efrac=float(v[1,50:].sum()/v[1].sum()*100) if v[1].sum()>0 else 0,
                 wall=float(z["seconds"]), fd=fd_time if np.isfinite(fd_time) else None,
                 qerr=qerr, lerr=lerr, cerr=cerr)
        if name.removesuffix("i") in ("P1","P2"):
            x, y, depth = roster.design.PROBE
            assert y == 1536 and x%64 == depth%64 == 0 and tuple(q.xyz_m[:2]) == (x,y)
            interfaces = (np.flatnonzero(np.diff(q.ids[:,48,48]))+.5)*32
            assert len(interfaces) == 2
            velocity = q.table[q.ids[0,48,48],0]
            s["pair"] = dict(probe=depth, boundaries=interfaces.tolist(), vp=float(velocity),
                             time=float((2*interfaces[0]-depth-q.xyz_m[2])/velocity),
                             waves=cut[:,:,depth//64-1,x//64].tolist())
        return s, encode(compressed)


def build(work=roster.WORK, dest=HERE, names=None, single=False):
    names = roster.keys() if names is None else names
    assert names and len(set(names)) == len(names)
    dest.mkdir(exist_ok=True, parents=True)
    shots, imports, chunk, groups = {}, [], [], []
    size = 0
    def flush():
        data = "".join(chunk)
        if single:
            imports.append(f"<script>{data}</script>")
        else:
            # A new export must never display a cached waveform with fresh metrics.
            digest = hashlib.sha256(data.encode('ascii')).hexdigest()[:12]
            base = f"traces-{len(groups)}-{digest}.js"
            (dest/base).write_text(data)
            groups.append(base)
        chunk.clear()
    for k in names:
        if k not in roster.keys():
            raise ValueError(f"Unknown shot {k}")
        assert re.fullmatch("[a-zA-Z0-9-]+", k)
        shots[k], payload = one(k, work/k/"ui.npz")
        assignment = f'records["{k}"]="{payload}";\n'
        if size+len(assignment)>10_000_000 and not single:
            flush()
            size = 0
        shots[k]['group'] = len(groups)
        chunk.append(assignment)
        size += len(assignment)
    if chunk:
        flush()
    if not single:
        for old in dest.glob("traces-*.js"):
            if re.fullmatch(r'traces-\d+(-[a-f0-9]{12})?\.js',old.name) and old.name not in groups:
                old.unlink()
    page = (HERE/"template.html").read_text()
    for name,value in [("STYLE",(HERE/"style.css").read_text()), ("SCRIPT",(HERE/"explore.js").read_text()),
                       ("VOLUME",(HERE/"volume.js").read_text()),
                       ("PAYLOAD",json.dumps(dict(shots=shots,groups=groups), allow_nan=False, separators=(',',':'))),
                       ("BUNDLES","\n".join(imports))]:
        assert page.count("@@"+name+"@@") == 1
        page = page.replace("@@"+name+"@@",value)
    path = dest/"Seismic-Explorer.html"
    path.write_text(page)
    print(f"{path} · {len(shots)} records, {len(groups)} external bundle(s)")
    missing = [k for k,s in shots.items() if not s['controls']]
    if missing:
        print("Pending controls for", *missing)
    print("Largest display compression errors (%)", *(max(r[k] for r in shots.values()) for k in ("qerr","lerr","cerr")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--single", action="store_true", help="Build a single offline file in .runs/standalone/")
    p.add_argument("--cases", nargs="+", help="Limit to these shot IDs in a separate .runs/selection/ export")
    args = p.parse_args()
    dest = ROOT/".runs/selection" if args.cases else ROOT/".runs/standalone" if args.single else HERE
    build(dest=dest, single=args.single, names=args.cases)
