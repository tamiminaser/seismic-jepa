"""Bundle model, solver and interactive display into one offline HTML file."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
text=(root/'index.html').read_text()
for tag,file in [('SOLVER','solver.js'),('INTERFACE','interface.js')]:
    text=text.replace('/*'+tag+'*/',(root/file).read_text())
weights=json.loads((root/'model.json').read_text())['weights']
text=text.replace('/*WEIGHTS*/',json.dumps(weights)).replace('/*PRIOR*/',(root/'stage2-weights.json').read_text())
(root/'Wavefield-Stage3.html').write_text(text)
