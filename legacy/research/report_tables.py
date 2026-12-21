"""Check paired forecasts and reproduce the main numerical tables. Python 3.10+."""
import csv
import json
import re
from pathlib import Path
from statistics import median
from math import isclose

root = Path(__file__).resolve().parent

def read(name):
    return json.loads((root / name).read_text())

def same(x, y):
    assert isclose(x, y, rel_tol=1e-8, abs_tol=1e-9), (x, y)

def pct(x):
    return round(100 * x, 8)

records = read('audit.json')
assert len(records) == 28
runs = {(r['id'], r['mode']): r for r in records}
assert len(runs) == 28
for r in records:
    same(r['linear']**2, r['inside']**2 + r['projection']**2)
    same(r['lift']**2, r['inside']**2 + r['outside']**2)
    assert r['nsteps'] == len(r['errors'])
    for step, (time, linear, lift, retained, omitted, restored) in enumerate(r['errors'], 1):
        assert time == r['handoff'] + step * 8
        same(linear**2, retained**2 + omitted**2)
        same(lift**2, retained**2 + restored**2)

def write(name, rows):
    with (root/name).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

original = read('model/guided-results.json')

assert len(original) == 12
paired = []
for r in original:
    key, methods = r['id'], r['methods']
    label = ('N' if key.startswith('blind') else 'R') + str(int(key[-1])+1)
    a, b = runs[key, 'F'], runs[key, 'L']
    assert a['handoff'] == b['handoff'] and a['errors'][-1][0] == b['errors'][-1][0] == 320
    same(a['linear'], methods['physics']['overall'])
    same(b['linear'], methods['learned']['overall'])
    same(b['lift'], methods['guided']['overall'])
    same(a['projection'], b['projection'])
    same(a['lift'], methods['fixedDetail']['overall'])
    same(a['gatherLift'], methods['fixedDetail']['gather'])
    paired.append(dict(shot=label, id=key, source=r['source'], Hz=r['freq'], handoff_ms=a['handoff'],
        frames=a['nsteps'], galerkin=pct(methods['gal24']['overall']), zero=pct(methods['zero']['overall']),
        fixed=pct(a['linear']), learned=pct(b['linear']), fixed_detail=pct(a['lift']), learned_detail=pct(b['lift']),
        projection=pct(a['projection']), fixed_inside=pct(a['inside']), learned_inside=pct(b['inside']),
        fixed_outside_detail=pct(a['outside']), learned_outside_detail=pct(b['outside']),
        gather_fixed=pct(a['gatherLinear']), gather_learned=pct(b['gatherLinear']),
        gather_fixed_detail=pct(a['gatherLift']), gather_learned_detail=pct(b['gatherLift']),
        contact_fixed=pct(methods['physics']['contact']), contact_learned=pct(methods['learned']['contact']),
        contact_learned_detail=pct(methods['guided']['contact'])))
assert [r['shot'] for r in paired] == [f'N{i}' for i in range(1,4)] + [f'R{i}' for i in range(1,10)]
cols = list(paired[0])[6:12]
for group in (paired[:3], paired[3:]):
    for r in group:
        print(r['shot'], *(f'{r[k]:.2f}' for k in cols))
    print('Medians', *(f'{median(r[k] for r in group):.2f}' for k in cols))
for left, right, n in [('fixed','learned',12), ('fixed_detail','learned_detail',12),
                       ('gather_fixed','gather_learned',11), ('gather_fixed_detail','gather_learned_detail',12),
                       ('contact_fixed','contact_learned',12)]:
    assert sum(r[left] > r[right] for r in paired) == n
    print(left, right, 'improvements', n, 'of', len(paired))


cross = []
for r in records:
    if not r['id'].startswith('cross-'):
        continue
    assert r['nsteps'] == 24 and r['location'] == [12,30,18]
    cross.append(dict(source=r['source'], Hz=r['f'], handoff_ms=r['handoff'], frames=r['nsteps'],
                      projection=pct(r['projection']), inside=pct(r['inside']), outside=pct(r['outside']),
                      total=pct(r['lift']), gather=pct(r['gatherLift'])))
assert len(cross) == 4
same(cross[0]['total'], paired[3]['learned_detail'])
for r in cross:
    print(r['source'],r['Hz'], *(f'{x:.2f}' for x in list(r.values())[4:]))

# Check the two case-by-case tables against either the single-file or split LaTeX source.
paper = root.parent
tex = (paper / 'Seismic-JEPA.tex').read_text()
tex = re.sub(r'\\input\{(\w+)\}', lambda m: (paper / (m.group(1)+'.tex')).read_text(), tex)
def check_row(prefix, expected):
    lines = [s for s in tex.splitlines() if s.startswith(prefix) and '.' in s]
    assert len(lines) == 1, prefix
    numbers = re.findall(r'\d+\.\d+',lines[0])
    assert numbers == [f'{x:.2f}' for x in expected], (prefix, numbers, expected)
for r in paired:
    check_row(r['shot']+'&', [r[k] for k in cols])
for r in cross:
    check_row(r['source'].capitalize()+', '+str(r['Hz'])+r'\,Hz &',list(r.values())[4:])
write('paired-results.csv', paired)
write('matched-sources.csv', cross)
print('All case-by-case values in Tables 3 and 5 verified.')

# Relative two-norm of the three-component differences, with both time endpoints.
bounds = []
for key in ('explosion', 'x', 'vertical'):
    data = read('bounds-'+key+'.json')
    line = []
    for j, name in enumerate(data['faces'],1):
        def residual(pad):
            return sum((x-y)**2 for f,g in zip(data[pad], data['48']) if f[0]>=144
                       for x,y in zip(f[j],g[j]))
        refnorm=sum(x*x for f in data['48'] if f[0]>=144 for x in f[j])
        value = 100*(residual('16')/residual('1'))**0.5
        if j<=5:line.append(value)
        bounds.append(dict(shot=key,receiver=name,remaining_wall_mismatch_pct=value,
                           mismatch_relative_to_wide_pct=100*(residual('16')/refnorm)**0.5))
    # Regression values from the five receiver columns in the free-surface snapshot.
    assert [round(x, 2) for x in line] == {
        'explosion': [2.32, 2.35, 2.32, 2.35, 2.08],
        'x': [7.01, 6.69, 1.46, 1.63, 1.67],
        'vertical': [4.26, 13.20, 7.04, 4.25, 17.99],
    }[key]
write('boundary-results.csv',bounds)
assert all(x['rel']<1e-12 for x in read('surface.json'))
for j in range(3):
    val=read('validation'+str(j)+'.json')
    assert min(val,key=lambda x:x['pooled'])['reg']==0.01
wide=read('wide-check.json')['scores']
assert abs(wide['estimatedToStandard']-original[3]['methods']['guided']['overall'])<1e-6
for k in ['standardToWide','estimatedToWide']:
    assert f'{100*wide[k]:.2f}' in tex
print('Archived receiver tests, three image tests, wider FD and model choice verified.')
