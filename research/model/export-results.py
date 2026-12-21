"""Flatten the saved shot metrics. Columns ending in pct are percentages."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
get=lambda name:json.loads((root/name).read_text())
secs=get('refined-timings.json')['shots']['basin']['solvers']
def rows():
    for item,full in zip(get('refined-results.json'),get('full-results.json'),strict=True):
        assert (item['basin'],item['shot'])==(full['basin'],full['shot'])
        for model,m in {**item['methods'],'poly6':full}.items():
            data={k:item[k] for k in ('basin','shot','source','freq','sx','sy','sz')}
            data.update(model=model,state_ratio=m['compression'],contact_nodes=m['contactNodes'])
            for k in ('overall','floor','dynamic','contact','gather','last'):
                data[k+'_pct']=100*m[k]
            for k,err in zip('xyz',m['errors']):
                data['u'+k+'_pct']=100*err
            data['median_ms']=secs[model]['ms'] if (item['basin'],item['shot'])==('basin','offset') and model in secs else None
            yield data
with (root/'comparison.csv').open('w',newline='') as f:
    allrows=list(rows())
    w=csv.DictWriter(f,fieldnames=list(allrows[0]))
    w.writeheader()
    w.writerows(allrows)
print(len(allrows),'comparisons')
