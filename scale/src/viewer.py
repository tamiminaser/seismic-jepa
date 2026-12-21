"""Build an offline viewer from the computed 3D runs. No simulated scores in the UI."""
from summarize import *
import gzip,base64

def pack(a):
    return base64.b64encode(gzip.compress(a.tobytes(),compresslevel=5,mtime=0)).decode()
def panels(key,folder=None,params=None):
    details,images=harvest(key,folder)
    data=images['reference']
    sections={}
    for name,x in images.items():
        if name!='reference':x=x-data
        field=x[:,:-1]
        scale=float(np.max(np.abs(field)) or 1)/32766
        sections[name]=[scale,pack(np.rint(field/scale).astype('<i2')),pack(images[name][:,-1].astype('<f4'))]
    args=params or SHOTS[key]
    ids=earth(args)
    assert np.array_equal(ids,np.fromfile((folder or work/key)/'rock.bin','u1').reshape(ids.shape))
    return dict(params=args,rock=pack(ids),images=sections,metrics=details)
def build(content,path):
    data=dict(shots=content,rocks=ROCK)
    if (OUT/'grid.json').exists():data['grid']=json.loads((OUT/'grid.json').read_text())
    if (OUT/'grid.npz').exists():data['gridLine']=np.load(OUT/'grid.npz')['line'].tolist()
    if (OUT/'patch.npz').exists():
        a=np.load(OUT/'patch.npz')
        data['local']={k:v.tolist() for k,v in a.items()}
    t=(ROOT/'ui/template.html').read_text()
    t=t.replace('/*STYLE*/',(ROOT/'ui/main.css').read_text()).replace('/*JS*/',(ROOT/'ui/viewer.js').read_text())
    t=t.replace('/*DATA*/',json.dumps(data,separators=(',',':'),allow_nan=False))
    path.write_text(t);print(path,path.stat().st_size)
if __name__=='__main__':
    keys=sys.argv[1:] or ['R1','R2','R3','R7']
    if any(k not in SHOTS or k[0] not in 'NR' for k in keys):
        sys.exit('Select comparison shots N1–N3 and R1–R9 only')
    build({k:panels(k) for k in keys},ROOT.parent/'Wavefield-Guided.html')
