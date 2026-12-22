"""Sequential CPU timings with the same output request, excluding serialization."""
import argparse, json, platform, sys, time, tempfile
from pathlib import Path
import numpy as np
import torch
from predict import load_model, native, predict, MODAL, METHODS, SHAPE
from cases3d import WORK, OUT, prepare, TRAIN, VALID
from score import EXAMPLES


def bench(repetitions):
    # The Python weights are resident. Native timers include coefficient parsing.
    models = {m:load_model(m) for m in METHODS+['fine']}
    stats = dict(platform=platform.platform(), python=sys.version.split()[0],
                 numpy=np.__version__, torch=torch.__version__,
                 torch_threads=torch.get_num_threads(), repetitions=repetitions,
                 cases={}, offline_seconds={})
    for key in TRAIN+VALID:
        stats['offline_seconds'][key] = {
            m:float((WORK/key/(m+'.time')).read_text()) for m in ('base','fixed','fine')}
    def run(m):
        if m in MODAL or m=='fno':
            vol, line, elapsed = predict(m,models[m],key,folder)
            assert vol.shape==SHAPE and np.isfinite(vol).all()
            assert m=='fno' or (line.shape==(140,96) and np.isfinite(line).all())
            return elapsed
        return native(folder,m,models[m],False)[2]

    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder=Path(tmp)
        key=EXAMPLES[0]
        prepare(key,folder)
        for m in ('modal_field','jepa','fno'):
            print('Warmup',m,run(m),flush=True)
        for i,key in enumerate(EXAMPLES):
            prepare(key,folder)
            case={m:[] for m in METHODS+['fine']}
            stats['cases'][key]=case
            for r in range(repetitions):
                off=(i*4+r*7)%len(METHODS)
                order=METHODS[off:]+METHODS[:off]
                if r%2:order.reverse()
                if r==i%repetitions:order.insert(i*5,'fine')
                for m in order:
                    elapsed=run(m)
                    case[m].append(elapsed)
                    print(time.strftime('%H:%M:%S'),key,r,m,round(elapsed,4),flush=True)
            (WORK/'partial-bench.json').write_text(json.dumps(stats,indent=2)+'\n')
    (OUT/'bench.json').write_text(json.dumps(stats,indent=2)+'\n')
    summarize(stats)


def summarize(stats):
    assert list(stats['cases']) == EXAMPLES
    for m in METHODS+['fine']:
        seq=[case[m] for case in stats['cases'].values()]
        assert all(len(row)==(1 if m=='fine' else stats['repetitions']) and min(row)>0
                   and np.isfinite(row).all() for row in seq)
        seconds=np.median(seq,axis=1)
        print(m,*np.round(seconds,4), 'median', round(float(np.median(seconds)),4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--repetitions',type=int,default=2)
    a=p.parse_args()
    if a.check:summarize(json.loads((OUT/'bench.json').read_text()))
    elif a.repetitions>=2:bench(a.repetitions)
    else:p.error('At least two repeats required')
