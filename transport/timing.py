"""Check saved CPU measurements, or rerun on an idle host with --run."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / ".runs"
RESULT = HERE / "results/timing.json"
CASES = ("W1", "W4", "W5")
METHODS = ("D", "B", "fixed", "field", "structured_initial")
INPUTS = ("rock.bin", "case.txt", "force.txt")
TICKS = 4
SHAPES = {"volume": [70, 39, 48, 48, 3], "line": [140, 96]}


def commands():
    frozen = json.loads((HERE / "results/frozen.json").read_text())
    field = json.loads((ROOT / "transfer/results/parameters.json").read_text())["field"]["theta"]
    wave = json.loads((ROOT / "wave/results/models.json").read_text())["initial"]["weights"]

    def args(w, count):
        if len(w) != count or not all(map(math.isfinite, w)):
            raise ValueError("Invalid frozen weights")
        return list(map(str, w))

    return {
        **{m: ["transport/circuit", "-", str(TICKS), "0", *args(frozen[m]["weights"], 16)]
           for m in ("D", "B")},
        "fixed": ["transfer/run", "fixed", "-"],
        "field": ["transfer/run", "predict", "-", *args(field, 12)],
        "structured_initial": ["wave/network", "-", "700", *args(wave, 24)]
    }


def digest(data):
    return hashlib.sha256(data).hexdigest()


def orders(i):
    order = list(METHODS[i:] + METHODS[:i])
    return [order, order[::-1]]


def prepare():
    cmd = commands()
    for exe, *_ in cmd.values():
        if not os.access(RUN / exe, os.X_OK):
            raise FileNotFoundError(RUN / exe)
    for case in CASES:
        for name in INPUTS:
            if not (RUN / "transfer" / case / name).stat().st_size:
                raise ValueError(f"Empty {name} for {case}")
    return cmd


def measure(m, command, cwd):
    # Each invocation has a fresh process, with only three input files in cwd.
    exe, *args = command
    start = time.perf_counter()
    stdout = subprocess.check_output([RUN / exe, *args], cwd=cwd, text=True)
    wall = time.perf_counter() - start
    times = list(map(float, stdout.split()))
    record = {"wall_s": wall}
    if m in ("D", "B"):
        record["setup_s"], record["native_s"] = times
    elif m == "structured_initial":
        record["native_s"], tail = times
        if tail != 0:
            raise ValueError("Unexpected extended stability rollout")
    else:
        record["native_s"], = times
    return record


def summarize(data, key):
    return {m: median(median(x[key] for x in data["cases"][k][m]) for k in CASES)
            for m in METHODS}


def run():
    cmd = prepare()
    data = {
        "cases": {}, "orders": {}, "warmup_W1": {}, "archived_fine_s_unmatched": {},
        "shapes": SHAPES, "ticks": TICKS,
        "host": {"os": platform.system(), "release": platform.release(),
                 "machine": platform.machine(), "logical_cpus": os.cpu_count(),
                 "env": {k: os.environ.get(k) for k in
                         ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")}},
        "argv_sha256": digest(json.dumps(cmd, sort_keys=True).encode()),
        "executable_sha256": {exe: digest((RUN / exe).read_bytes()) for exe, *_ in cmd.values()},
        "inputs_sha256": {}
    }
    for i, k in enumerate(CASES):
        source = RUN / "transfer" / k
        archive = source / "fine.time"
        if archive.exists():
            # Recorded when creating the bank. Excluded from all matched summaries.
            data["archived_fine_s_unmatched"][k] = float(archive.read_text())
        with TemporaryDirectory() as tmp:
            for name in INPUTS:
                shutil.copyfile(source / name, Path(tmp) / name)
            data["inputs_sha256"][k] = {name: digest((Path(tmp) / name).read_bytes()) for name in INPUTS}
            if i == 0:
                data["warmup_W1"] = {m: measure(m, cmd[m], tmp) for m in METHODS}
                print("Warm-ups finished", flush=True)
            data["cases"][k] = {m: [] for m in METHODS}
            data["orders"][k] = orders(i)
            for order in data["orders"][k]:
                for m in order:
                    data["cases"][k][m].append(measure(m, cmd[m], tmp))
                print(k, order, flush=True)
            if set(os.listdir(tmp)) != set(INPUTS):
                raise ValueError("Unexpected output files")
    data["median_s"] = summarize(data, "native_s")
    data["wall_median_s"] = summarize(data, "wall_s")
    return data


def check(data):
    def need(ok):
        if not ok:
            raise ValueError("Timing archive violates benchmark protocol")

    def valid(m, record):
        need(all(t > 0 and math.isfinite(t) for t in record.values()))
        need(record["native_s"] <= record["wall_s"] + 1e-4)
        if m in ("D", "B"):
            need(record["setup_s"] < record["native_s"])

    need(data["ticks"] == TICKS and data["shapes"] == SHAPES)
    need(data["argv_sha256"] == digest(json.dumps(commands(), sort_keys=True).encode()))
    need(set(data["cases"]) == set(CASES) and set(data["warmup_W1"]) == set(METHODS))
    for m in METHODS:
        valid(m, data["warmup_W1"][m])
    for i, k in enumerate(CASES):
        need(data["orders"][k] == orders(i) and set(data["cases"][k]) == set(METHODS))
        need(set(data["inputs_sha256"][k]) == set(INPUTS))
        for m, records in data["cases"][k].items():
            need(len(records) == 2)
            for record in records:
                valid(m, record)
    for k, value in data["archived_fine_s_unmatched"].items():
        need(k in CASES and math.isfinite(value) and value > 0)
    need(data["median_s"] == summarize(data, "native_s"))
    need(data["wall_median_s"] == summarize(data, "wall_s"))
    print("Median native seconds per shot", data["median_s"])
    print("Median process wall seconds per shot", data["wall_median_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Replace the saved timing archive")
    mode.add_argument("--plan", action="store_true", help="Check binaries and input paths only")
    option = parser.parse_args()
    if option.plan:
        print("Ready", list(prepare()), CASES)
    elif option.run:
        result = run()
        check(result)
        RESULT.write_text(json.dumps(result, indent=2) + "\n")
    else:
        check(json.loads(RESULT.read_text()))
