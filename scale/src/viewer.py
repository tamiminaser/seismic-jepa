"""Build or restyle the offline comparison viewer without using display pixels for scoring."""
from summarize import *
import argparse
import gzip
import base64


def pack(a):
    return base64.b64encode(gzip.compress(a.tobytes(),compresslevel=5,mtime=0)).decode()


def panels(key,folder=None,params=None):
    details,images=harvest(key,folder)
    data=images['reference']
    sections={}
    for name,x in images.items():
        # Preserve a small residual independently of the stronger reference.
        # Use the original, unquantized receiver samples for the CSV export.
        if name!='reference':
            x=x-data
        field=x[:,:-1]
        scale=float(np.max(np.abs(field)) or 1)/32766
        sections[name]=[scale,pack(np.rint(field/scale).astype('<i2')),pack(images[name][:,-1].astype('<f4'))]
    args=params or SHOTS[key]
    ids=earth(args)
    if not np.array_equal(ids,np.fromfile((folder or work/key)/'rock.bin','u1').reshape(ids.shape)):
        raise ValueError(f'Stale model data for {key}')
    return dict(params=args,rock=pack(ids),images=sections,metrics=details)


def render(data,path):
    ui=ROOT/'ui'
    t=(ui/'template.html').read_text()
    t=t.replace('/*STYLE*/',(ui/'main.css').read_text()).replace('/*JS*/',(ui/'viewer.js').read_text())
    payload=json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    path.write_text(t.replace('/*DATA*/',payload))
    print(path,path.stat().st_size)


def build(content,path):
    data=dict(shots=content,rocks=ROCK)
    if (OUT/'sampling.json').exists():
        properties=json.loads((OUT/'sampling.json').read_text())['rock']
        data['minSpeed']=min(r['min_phase'] for r in properties)
    if (OUT/'grid.json').exists() and (OUT/'grid.npz').exists():
        data['grid']=json.loads((OUT/'grid.json').read_text())
        with np.load(OUT/'grid.npz') as g:
            data['gridLine']=g['line'].tolist()
    if (OUT/'domain.json').exists() and (OUT/'domain.npz').exists() and 'grid' in data:
        domain=json.loads((OUT/'domain.json').read_text())
        with np.load(OUT/'domain.npz') as d:
            np.testing.assert_array_equal(d['lines'][2],data['gridLine'][0])
            data['domainLines']=d['lines'].tolist()
            for name,comparison in domain['pairs'].items():
                for k in ('volume','line'):
                    data['grid'][k][name]=comparison[k]
    if (OUT/'patch.npz').exists():
        with np.load(OUT/'patch.npz') as patch:
            data['local']={k:v.tolist() for k,v in patch.items()}
    render(data,path)


def repack(source,target):
    """Rebuild only the UI. Keep all recorded data together, including the rock table."""
    html=source.read_text()
    _,start,rest=html.partition('<script>const data=')
    payload,stop,_=rest.partition(';\n')
    if not (start and stop):
        raise ValueError('Missing embedded data in the supplied viewer')
    data=json.loads(payload)
    if not data.get('shots') or not data.get('rocks'):
        raise ValueError('Missing shot panels or material properties')
    render(data,target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('shots',nargs='*',help='Comparison shots N1–N3 or R1–R9')
    p.add_argument('--repack',action='store_true',help='Rebuild the UI from the committed HTML, reusing all embedded data')
    default=ROOT.parent/'Wavefield-Guided.html'
    p.add_argument('--output',type=Path,default=default,help='Write to a separate HTML file')
    args=p.parse_args()
    if args.repack:
        if args.shots:
            p.error('Choose --repack or a new selection of shots')
        repack(default,args.output)
    else:
        keys=args.shots or ['R1','R2','R3','R7']
        if any(k not in SHOTS or k[0] not in 'NR' for k in keys):
            p.error('Select comparison shots N1–N3 and R1–R9 only')
        build({k:panels(k) for k in keys},args.output)
