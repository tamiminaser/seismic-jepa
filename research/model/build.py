"""Pack the interactive 3D elastic experiment into a self-contained HTML file."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def read(name):return (root/name).read_text()
s=read('index.html')
summary=json.loads(read('results.json'))
for rec in summary['measurements'].values():rec.pop('trace')
for tag,text in [('SOLVER',read('solver.js')+'\n'+read('presets.js')),('INTERFACE',read('render.js')+'\n'+read('interface.js')),
    ('WEIGHTS',json.dumps(json.loads(read('model.json'))['weights'])),('PRIOR',read('stage4-weights.json')),('BENCH',json.dumps(summary))]:
    s=s.replace('/*'+tag+'*/',text)
(root/'Wavefield-Stage5.html').write_text(s)
