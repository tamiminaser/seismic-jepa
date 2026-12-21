"""Bundle the open-boundary simulator and results from the revised model."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):return (root/name).read_text()
checks={'boundaries':{k:json.loads(read('../bounds-'+k+'.json')) for k in ['vertical','explosion','x']},'surface':json.loads(read('../surface.json'))}
checks['guided']=json.loads(read('guided-results.json'))
assert len(checks['guided'])==12
checks['heads']=json.loads(read('heads.json'))
checks['guidedTiming']={k:r['ms'] for k,r in json.loads(read('guided-timings.json'))['shots']['basin']['solvers'].items()}
def knob(spec):
    k,name,lo,hi,value=spec
    return f'<div class="setting"><label for="{k}">{name}<output id="{k}Out"></output></label><input type="range" id="{k}" min="{lo}" max="{hi}" value="{value}"></div>'
structure=[('width','Salt size',0,192,158),('throwM','Fault throw',0,148,78),('relief','Fold relief',0,132,70),('channelWidth','Channel width',0,176,96)]
clip=[('top','Top depth',0,470,118),('xcut','X cut',0,640,256),('ycut','Y cut',0,640,365),('depth','Cut depth',480,640,570)]
panel=read('basin.html')
for k,group in [('bodyControls',structure),('clipControls',clip)]:
    panel=panel.replace('id="'+k+'"></div>','id="'+k+'">'+''.join(map(knob,group))+'</div>')
html=read('index.html').replace('<!--BC-->',read('boundary.html')).replace('<!--BASIN-->',panel).replace('<!--SURVEY-->',read('survey.html')).replace('/*EARTH_STYLE*/',read('basin.css'))
for key,err in json.loads(read('../wide-check.json'))['scores'].items():
    html=html.replace('{{'+key+'}}',f'{100*err:.2f}%')
package=html+'\n<script id="solverCode">\n'+read('solver.js')+read('presets.js')+read('closure.js')+read('latent.js')
package+='\nconst {simulate}=makeEngine(core,'+read('basis.json')+','+read('heads.json')+',buildClosure);\n</script>\n'
js=read('earth.js')+read('interface.js').replace('/*STUDIO*/',read('explorer.js')+read('gather.js')+read('boundaries.js'))
package+='<script>\nconst checks='+json.dumps(checks,separators=(',',':'))+';\n'+js+'\n</script>\n</body></html>\n'
(root/'Wavefield-Guided.html').write_text(package)
