"""Report per-shot metrics as percentages, keeping fresh cases separate."""
import statistics as stats
from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
rows=json.loads((root/'guided-results.json').read_text())
assert len(rows)==12
methods=['gal24','zero','physics','learned','fixedDetail','guided']
measures=['overall','dynamic','floor','projection','contact','gather','last']
with (root/'guided-scores.csv').open('w',newline='') as f:
    w=csv.writer(f)
    args=['id','source','freq','sx','sy','sz','width','throwM','relief','channelWidth']
    w.writerow(args+['top_bc','sides_base_bc','pad_cells','method','volume_pct','inside_pct','outside_pct','pod_projection_pct','contact_pct','gather_pct','final_pct'])
    for row in rows:
        for name in methods:
            rec=row['methods'][name]
            w.writerow([row[k] for k in args]+["traction_free","exponential_sponge",16,name]+[100*rec[k] for k in measures])
for label,a in [('reserved',rows[:3]),('repeat',rows[3:]),('all',rows)]:
    print(label, 'volume, inside, outside, raw projection, contacts, gather and last frame (medians in %)')
    for name in methods:
        print(name,*(f"{stats.median(r['methods'][name][k]*100 for r in a):.3f}" for k in measures))
    print('paired improvements in volume / inside / contacts / gather')
    for m,n in [('guided','gal24'),('learned','zero'),('learned','physics'),('guided','learned')]:
        print(m,n,*(sum(r['methods'][m][k]<r['methods'][n][k]-1e-10 for r in a) for k in ['overall','dynamic','contact','gather']))
