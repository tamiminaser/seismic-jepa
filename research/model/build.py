"""Assemble the offline app from source files, weights and benchmark records."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def read(name):return (root/name).read_text()
s=read('index.html')
records=json.loads(read('benchmark.json'))['cases']
errors=json.loads(read('results.json'))
bench=[]
for row in records:
    n=row['cfg']['n']
    r=next(a for a in errors if a['name']=='dome'+str(n+1))
    key={'coarse':'basic','matched':'corrected','full':'full','fd':'none'}[row['cfg']['grid']]
    bench.append([n+1,row['cfg']['grid'],row['medianMs'],row['peakMiB'],r.get(key)])
for tag,text in [('SOLVER',read('solver.js')),('INTERFACE',read('render.js')+'\n'+read('interface.js')),
    ('WEIGHTS',json.dumps(json.loads(read('model.json'))['weights'])),('PRIOR',read('stage2-weights.json')),('BENCH',json.dumps(bench))]:
    s=s.replace('/*'+tag+'*/',text)
(root/'Wavefield-Stage4.html').write_text(s)
