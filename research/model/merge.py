import json
from pathlib import Path
parts=[json.loads(Path(f'part-{k}.json').read_text()) for k in range(4)]
x=parts[0].copy()
for s,count in [('train',48),('validation',12)]:
    x[s]=sorted(sum((a[s] for a in parts),[]), key=lambda q:(q['shot'],q['offset']))
    assert len(x[s])==count
Path('statistics.json').write_text(json.dumps(x))
