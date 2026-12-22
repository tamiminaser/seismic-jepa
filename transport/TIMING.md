# Full-output CPU timing

[The benchmark](timing.py) runs one source from rest in each [blind geology](BANK.md). W1 and W5 use oblique forces, W4 a double couple. Every method produces 70 three-component displacement volumes at 39 × 48 × 48 sites and 140 vertical samples at each of 96 receivers. This comparison measures single-shot latency. A speed advantage for the scientific task would also require comparable accuracy.

On the recorded 10-logical-CPU arm64 Mac, both circuits took about 0.9 seconds per shot. The faster of B and D varied by case. The shared circuit accounts for the lower cost relative to the three older controls. The timings give no evidence that adding JEPA during training reduces the cost of a forecast.

| Method | W1 native (s) | W4 native (s) | W5 native (s) | Median native (s) | Median process wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| D | 0.908 | 0.884 | 0.908 | 0.908 | 0.919 |
| B | 0.894 | 0.907 | 0.882 | 0.894 | 0.906 |
| Fixed | 1.899 | 1.901 | 1.894 | 1.899 | 1.922 |
| Field | 2.232 | 2.223 | 2.177 | 2.223 | 2.248 |
| Structured initial | 2.990 | 2.852 | 2.966 | 2.966 | 2.988 |

## Protocol

Each executable sees only `case.txt`, `rock.bin` and `force.txt` in its working directory. Each method runs once on W1 to warm the file cache. Timed runs use fresh processes, one at a time. We rotate the five-method order for each case, then reverse it for the second pass on that case. The summary takes the median of the two runs for each case and the median across the three cases. The [archive](results/timing.json) includes raw observations, the excluded warm-ups, the execution order, host information and input, command and binary digests.

- The native clock includes material processing, source construction, propagation, receiver readout and volume sampling in memory. Each program preallocates the final output arrays before starting its clock. Neither training nor output serialization is timed.
- [B and D](circuit.cpp) run the same circuit with four updates per 40 ms. The training objective changes the weights only. Their recorded setup times are already included in the native total.
- [Fixed and field](../transfer/src/run.cpp) parse the short source vector before their clock starts. The circuit and [structured recurrence](../wave/network.cpp) parse it inside the clock. The structured recurrence runs 700 updates. The reduced solvers and recurrence check finite samples after timing. The circuit skips that extra pass in memory-only mode.
- Process wall time also captures startup, allocation, the extra scans where present, and shutdown. All builds use CPU parallelism. OS scheduling and power state are uncontrolled. These few repeats cannot establish a small timing difference between B and D.
- Where present, `archived_fine_s_unmatched` preserves the earlier 32 m reference timings from `fine.time`. Those simulations may have shared CPU resources with other jobs. They are excluded from both summaries and all speed comparisons.

## Reproduce

From the repository root, `python transport/timing.py` checks saved measurements, frozen command arguments and medians without running any model. To replace the archive on an idle host, use the [project dependencies](../transfer/README.md) and run the following. The inputs command is needed only when the W input files are absent.

```sh
export VECLIB_MAXIMUM_THREADS=1
sh transfer/build.sh
sh wave/build.sh
sh transport/build.sh
python transport/bank.py inputs
python transport/timing.py --plan
python transport/timing.py --run
python transport/timing.py
```
