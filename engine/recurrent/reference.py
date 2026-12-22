"""Run the original staggered 3D finite differences on homogeneous examples."""
import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from cases import ROOT, WORK, TRAIN, VALID, TEST, shot
from cases3d import prepare

REPORT = Path(__file__).resolve().parent/'results'/'reference.json'
AUX = WORK / "refinement"
BINARY = ROOT/'.runs/transfer/run'
SHAPES = {'vol': (70,39,48,48,3), 'line': (140,96)}


def generate(key):
    folder = WORK/key
    q = shot(key)
    prepare(q, folder)
    print(time.strftime('%T'), 'start', key, flush=True)
    marker = folder/'fine.time'
    marker.unlink(missing_ok=True)
    elapsed = float(subprocess.check_output([BINARY, 'fine', 'tmp-fine'], cwd=folder))
    for ext, shape in SHAPES.items():
        src = folder/f'tmp-fine.{ext}'
        assert src.stat().st_size == 4 * np.prod(shape)
        arr = np.memmap(src, '<f4', 'r', shape=shape)
        assert np.isfinite(arr).all() and np.any(arr)
        del arr
        src.replace(folder/f'fine.{ext}')
    marker.write_text(str(elapsed)+'\n')
    print(time.strftime('%T'), key, elapsed, flush=True)
    return elapsed


def build_aux():
    WORK.mkdir(parents=True, exist_ok=True)
    apple = platform.system() == "Darwin"
    command = ["clang++" if apple else "c++", "-std=c++17", "-O3", "-ffp-contract=fast", "-Iscale/src"]
    command += ["-DACCELERATE_NEW_LAPACK"] if apple else ["-fopenmp"]
    command += ["recurrent/refinement.cpp", "-o", AUX]
    command += ["-framework", "Accelerate"] if apple else ["-lopenblas"]
    subprocess.run(command, cwd=ROOT, check=True)


def compare(fd, finer):
    def squared_norm(a):
        return np.einsum("i,i->", a.ravel(), a.ravel())
    reference, residual = [], []
    for x,y in zip(fd, finer):
        x,y = x.astype(float), y.astype(float)
        reference.append(squared_norm(y))
        residual.append(squared_norm(x-y))
    k = len(fd)*4//7  # samples with t <= 0.8 s
    return dict(error=float(np.sqrt(sum(residual)/sum(reference))),
                late=float(np.sqrt(sum(residual[k:])/sum(reference[k:]))),
                reference_by_time=reference, residual_by_time=residual)


def auxiliary(kind, key="H1"):
    """Verify the baseline with a matching physical source, domain and outputs."""
    dest = WORK/key
    output = "extension" if kind=="extended" else kind
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        folder = Path(folder)
        q = shot(key)
        prepare(q, folder)
        if kind == "refined":
            # The physical origin and nominal padding are unchanged.
            assert not q.ids.any()
            np.zeros((160,192,192),dtype=np.uint8).tofile(folder/"rock.bin")
            path = folder/"case.txt"
            first, rest = path.read_text().split("\n",1)
            path.write_text("2 "+" ".join(first.split()[1:])+"\n"+rest)
        start = time.perf_counter()
        print(time.strftime("%T"), "start", key, kind, flush=True)
        subprocess.run([AUX, kind], cwd=folder, check=True)
        elapsed = time.perf_counter()-start
        results = {}
        for ext, shape in SHAPES.items():
            baseline = np.memmap(dest/f"fine.{ext}", "<f4", "r", shape=shape)
            test = np.memmap(folder/f"check.{ext}", "<f4", "r").reshape(-1,*shape[1:])
            n = shape[0]
            if len(test) != (n*10//7 if kind=="extended" else n) or not np.isfinite(test).all():
                raise ValueError(f"Invalid {kind} {ext} output")
            if kind == "extended":
                err = compare(baseline, test[:n])["error"]
                if err>1e-5:
                    raise ValueError(f"{ext} prefix changed by {err}")
                test[n:].tofile(dest/f"extension.{ext}")
                results[ext] = dict(prefix_error=err, prefix_identical=np.array_equal(baseline,test[:n]),
                                    added_frames=len(test)-n)
            else:
                results[ext] = compare(baseline, test)
                test.tofile(dest/f"{kind}.{ext}")
            del test, baseline
        (dest/f"{output}.json").write_text(json.dumps(results, allow_nan=False)+"\n")
        print(time.strftime("%T"), key, kind, elapsed, flush=True)
        return results


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def symmetry():
    """Swap x/y components and axes of the two horizontal training force pairs."""
    ratios = {}
    for a,b in (("T1","T2"), ("T4","T5")):
        x,y = [np.memmap(WORK/key/"fine.vol","<f4","r",shape=SHAPES["vol"]) for key in (a,b)]
        transposed = x.transpose(0,1,3,2,4)[...,[1,0,2]]
        ratios[f"{a}-{b}"] = compare(transposed,y)["error"]
    return ratios


def source_parameters(key):
    q = shot(key)
    return dict(vp_vs_rho=q.table[0,:3].tolist(), xyz_m=list(q.xyz_m), hz=q.hz,
                force=q.f.tolist(), moment=q.M.tolist())


def archive():
    runs = {}
    for key in TRAIN+VALID+TEST:
        folder = WORK/key
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            prepare(shot(key), tmp)
            for file in ("case.txt","rock.bin","force.txt"):
                if (Path(tmp)/file).read_bytes() != (folder/file).read_bytes():
                    raise ValueError(f"{key} changed {file}")
        seconds = float((folder/"fine.time").read_text())
        runs[key] = dict(input=source_parameters(key), seconds=seconds,
                         sha256={ext:digest(folder/f"fine.{ext}") for ext in SHAPES})
    checks = {}
    for name in ("extension", "halfdt", "refined"):
        path = WORK/"H1"/f"{name}.json"
        if path.is_file():
            checks[name] = json.loads(path.read_text())
    record = dict(platform=platform.system(), machine=platform.machine(), runs=runs, H1=checks, xy_symmetry=symmetry())
    verify(record)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


def verify(record):
    if not __debug__:
        raise RuntimeError("Run numerical checks with Python assertions enabled")
    if list(record["runs"]) != TRAIN+VALID+TEST:
        raise ValueError("Reference roster mismatch")
    for key, row in record["runs"].items():
        assert row["seconds"]>0 and all(len(row["sha256"][e])==64 for e in SHAPES)
        for field, values in source_parameters(key).items():
            np.testing.assert_allclose(values,row["input"][field],atol=1e-12,rtol=1e-12)
        q = shot(key)
        vp,vs,rho = q.table[0,:3]
        assert not q.ids.any() and not q.table[:,3:].any()
        assert rho>0 and vp>np.sqrt(4/3)*vs>0
        assert vs/(2.78*q.hz*32)>=6 and vp*.0025/32*np.sqrt(3)*7/6<1
    assert set(record["xy_symmetry"]) == {"T1-T2","T4-T5"}
    assert all(0 <= value < 1e-4 for value in record["xy_symmetry"].values())
    for kind, row in record["H1"].items():
        for ext, sub in row.items():
            n = SHAPES[ext][0]
            if kind=="extension":
                assert sub["prefix_error"]<=1e-5 and sub["added_frames"]==n*3//7
            else:
                a,b = sub["residual_by_time"], sub["reference_by_time"]
                assert len(a)==len(b)==n and min(a+b)>=0
                for name,k in [("error",0),("late",n*4//7)]:
                    np.testing.assert_allclose(sub[name], np.sqrt(sum(a[k:])/sum(b[k:])))
    print("Verified",len(record["runs"]),"FD metadata entries and H1 checks",list(record["H1"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="*", help="One or more cases. Without options, generate all.")
    p.add_argument("--extend", action="store_true", help="Extend H1 to +3.20 s")
    p.add_argument("--half-dt", action="store_true", help="Run H1 at 32 m, 1.25 ms")
    p.add_argument("--refine", action="store_true", help="Optional H1 at 16 m, 1.25 ms")
    p.add_argument("--archive", action="store_true", help="Summarize generated records")
    p.add_argument("--check-files", action="store_true", help="Also verify raw FD digests")
    p.add_argument("--check", action="store_true", help="Verify the archived FD summary")
    args = p.parse_args()
    options = (args.extend, args.half_dt, args.refine)
    keys = args.keys or ([] if any(options) or args.archive or args.check or args.check_files else TRAIN+VALID+TEST)
    if any(k not in TRAIN+VALID+TEST for k in keys):
        p.error("unknown shot")
    if keys and not BINARY.is_file():
        subprocess.run(["sh", "transfer/build.sh"], cwd=ROOT, check=True)
    for key in keys:
        generate(key)
    if any(options):
        build_aux()
    for enabled, kind in zip(options, ("extended","halfdt","refined")):
        if enabled:
            auxiliary(kind)
    if args.archive:
        archive()
    if args.check or args.check_files:
        record = json.loads(REPORT.read_text())
        verify(record)
        if args.check_files:
            for key,row in record["runs"].items():
                for ext in SHAPES:
                    if digest(WORK/key/f"fine.{ext}") != row["sha256"][ext]:
                        raise ValueError(f"Changed FD output {key}/fine.{ext}")
            print("Verified all raw baseline digests")
