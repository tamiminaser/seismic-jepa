"""Build one offline file. No external assets, runtime packages or server needed."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):return (root/name).read_text()
checks=json.loads(read('results.json'))
for report in checks['modes'].values():report.pop('trace')
checks['times']={k:{mid:{i:rec[i] for i in ('ms','speedup')} for mid,rec in row['solvers'].items()} for k,row in json.loads(read('benchmark.json'))['shots'].items()}
package=read('index.html')+'\n<script id="solverCode">\n'+read('solver.js')+read('presets.js')+read('latent.js')
package+='\nconst {simulate}=makeEngine(core,'+read('basis.json')+','+read('temporal.json')+');\n</script>\n'
package+='<script>\nconst checks='+json.dumps(checks,separators=(',',':'))+';\n'+read('interface.js')+'\n</script>\n</body></html>\n'
(root/'Wavefield-Stage6.html').write_text(package)
