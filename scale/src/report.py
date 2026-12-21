"""Keep the README measurements synchronized with the published run."""
import argparse
import json

import numpy as np

from earth import ROOT

README = ROOT.parent / 'README.md'
BEGIN = '<!-- measured-results:start -->'
END = '<!-- measured-results:end -->'


def read(name):
    return json.loads((ROOT/'results'/f'{name}.json').read_text())


def report():
    scores = read('scores')
    keys = [k for k in scores if k.startswith(('N', 'R'))]
    if len(keys) != 12:
        raise ValueError('Expected all 12 evaluation cases')
    ab = read('ablations')
    paired = ab['paired']
    linear, detail = paired['Linear volume'], paired['Volume with detail']
    grid = read('grid')
    exterior = read('domain')['pairs']['outgoing_extension']
    axis = read('axis')
    trace = read('receivers')
    line = paired['Receiver line with detail']
    patch = read('patch')['relative_l2']
    held = ab['one_step']['models']

    late = np.median([scores[k]['learned_detail']['last'] for k in keys])
    worst = max(keys, key=lambda k: scores[k]['learned_detail']['worst'])
    frame = np.argmax(scores[worst]['learned_detail']['curve'])

    def row(title, metric, suffix=''):
        cells = []
        for name in ('zero', 'fixed', 'learned'):
            if name == 'zero' and suffix:
                cells.append('—')
            else:
                values = [scores[k][name+suffix][metric] for k in keys]
                cells.append(f'{np.median(values):.3%}')
        return '| '+title+' | '+' | '.join(cells)+' |'

    def control(title, key):
        return f"| {title} | {grid['volume'][key]:.3%} | {grid['line'][key]:.3%} |"

    return f"""The fitted correction lowered the three-component volume error on **{linear['wins']} of 12 shots** when both methods used the same linear reconstruction. The median paired error reduction was **{linear['median_relative_pct']:.2f}%**. With detail restored it was **{detail['median_relative_pct']:.2f}%**. The clearest gain comes when fitting changes both prediction and reconstruction.

| Median error across 12 shots | No correction | Fixed weights | Fitted weights |
| --- | ---: | ---: | ---: |
{row('Predicted displacement coefficients','latent')}
{row('Volume with linear reconstruction','volume')}
{row('Volume with detail','volume','_detail')}
{row('Vertical receiver gather with linear reconstruction','line')}
{row('Vertical receiver gather with detail','line','_detail')}

Each error is a relative L2 norm pooled over 30 forecast frames against the **same 32 m direct simulation**. The paired reduction compares fixed and fitted errors within each shot before taking the median. The table takes a separate median for each method. That is why a small positive paired gain can coexist with a higher group median for the linear output.

With detail enabled, fitting lowered volume error on **{detail['wins']} of 12 shots** and gather error on **{line['wins']} of 12**. The median paired gather error **rose by {-line['median_relative_pct']:.2f}%**. At individual receivers the fitted reconstruction with detail improved {trace['detail']['improved']:,} of 1,152 traces. Its worst trace error was {trace['detail']['learned']['worst']:.3%}.

The pooled error gives strong arrivals more weight. For the fitted field with detail, the median error at 2.00 s was {late:.3%}. The largest single-frame error was {scores[worst]['learned_detail']['worst']:.3%} on {worst} at {0.84 + 0.04*frame:.2f} s. The 1.2 s forecast covers roughly two periods at the peak frequency.

In a separate [one-step test](scale/results/ablations.json), we withheld each of T5–T12 in turn, including all four of its time pairs. Fixed weights gave {held['Unit weights']['held_pct']:.3f}% joint prediction error, four displacement-only weights gave {held['Displacement only']['held_pct']:.3f}% and eight weights gave {held['Separate fields']['held_pct']:.3f}%. T1–T4 always stayed in training because they supplied the encoder. This test measures a single 40 ms step.

**Horizontal orientation matters.** We exchanged the X and Y axes of R1, then compared the fields after undoing the exchange. The direct simulator changed by {axis['fd_symmetry']:.5%}. The fitted forecast with detail changed by {axis['fitted_symmetry']:.3%} with the original encoder and just {axis['aligned_symmetry']:.5%} when we exchanged its two horizontal factors too. The weights stayed fixed. Keep the basis aligned with the coordinate convention of your data.

## How accurate is the simulation itself?

On R1, the fitted field with detail differs from its direct reference by **{grid['volume']['learned_base']:.3%}** on a common 64 m lattice. Compare that with the changes below. Each row uses the second direct simulation as the denominator.

| R1 direct-solver comparison | Three-component volume subset | Vertical receiver line |
| --- | ---: | ---: |
{control('2.50 vs 1.25 ms at 32 m','base_halfdt')}
{control('32 vs 16 m at 1.25 ms','halfdt_fine')}
{control('32 m, 2.50 ms vs 16 m, 1.25 ms','base_fine')}
| Standard vs extended domain at 32 m | {exterior['volume']:.3%} | {exterior['line']:.3%} |

The extent test moves the artificial sides and base 1,536 m farther out. The change reflects sensitivity to the finite domain. A wider run can still have reflected energy. The mesh and domain changes both exceed the prediction discrepancy. Low error against this solver alone cannot establish field accuracy.

In a separate shallow window, 8 m and 4 m direct simulations differ by {patch['12']['full']:.2%} at 12 Hz and {patch['16']['full']:.2%} at 16 Hz on the receiver gather. These tests cover the direct solver only."""


def update(check=False):
    contents = README.read_text()
    if contents.count(BEGIN) != 1 or contents.count(END) != 1:
        raise ValueError('Expected one measured-results block')
    prefix, block = contents.split(BEGIN)
    _, suffix = block.split(END)
    updated = prefix + BEGIN + '\n\n' + report() + '\n\n' + END + suffix
    if check:
        if updated != contents:
            raise ValueError('README measurements differ. Run python3 scale/src/report.py')
        print('Verified README measurements')
    elif contents != updated:
        README.write_text(updated)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    update(p.parse_args().check)
