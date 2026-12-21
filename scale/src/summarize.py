"""Collect native scores and measurements without using displayed, quantized images."""
from run import *
import csv
OUT=ROOT/'results'
def read(name,shape):
    a=np.fromfile(name,dtype='<f4').reshape(shape)
    assert np.isfinite(a).all(),name
    return a
def rel(x,y):
    diff=x.astype(float)-y
    return float(np.sqrt(np.sum(diff**2)/np.sum(y.astype(float)**2)))
def harvest(key,folder=None):
    path=folder or work/key
    truth=read(path/'ref.bin',(31,80,96))[1:]
    planes={'reference':truth}
    details={}
    for model in (['learned'] if key.startswith('V') else ['zero','fixed','learned']):
        m=np.fromstring((path/(model+'.score')).read_text(),sep=' ')
        assert len(m)==10 and np.isfinite(m).all()
        series=np.loadtxt(path/(model+'.curve'))
        assert np.array_equal(series[:,0],np.arange(1,31))
        for j in range(1 if model=='zero' else 2):
            label=model+('_detail' if j else '')
            f=path/(model+('' if j else '-linear')+'.bin')
            field=planes[label]=read(f,(30,80,96))
            err,line,last,worst=m[j*4:j*4+4]
            assert abs(line-rel(field[:,-1],truth[:,-1]))<1e-6
            assert abs(last-series[-1,j+1])<1e-6 and abs(worst-max(series[:,j+1]))<1e-6
            details[label]=dict(volume=float(err),line=float(line),last=float(last),worst=float(worst),
                               latent=float(m[8]),curve=list(series[:,j+1]))
    return details,planes
def refine():
    # Co-locate components on a common 64 m lattice and exclude the initial handoff.
    runs=[('R1','common','ref'),('R1fine','common','ref'),
          ('R1','learned-common','learned'),('R1time','common','ref')]
    data=[];line=[]
    for key,volume,gather in runs:
        n=30 if gather=='learned' else 31
        data.append(read(work/key/(volume+'.bin'),(n,39,48,48,3))[-30:])
        line.append(read(work/key/(gather+'.bin'),(n,80,96))[-30:,-1])
    assert np.array_equal(earth(SHOTS['R1'],2)[::2,::2,::2],earth(SHOTS['R1']))
    totals={}
    for name,(a,b,c,t) in [('volume',data),('line',line)]:
        totals[name]=dict(base_fine=rel(a,b),learned_base=rel(c,a),learned_fine=rel(c,b),
                          base_halfdt=rel(a,t),halfdt_fine=rel(t,b),
                          correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1]))
    x,y,l,t=data
    pairs=[(x,y),(x,l),(l,y),(x,0),(y,0),(x,t),(t,0),(t,y)]
    blocks=np.array([np.sum((a.astype(float)-b)**2,axis=(1,2,3,4)) for a,b in pairs])
    sample_sums=np.array([v.astype(float).sum(axis=(1,2,3,4)) for v in (x,y)])
    np.savez_compressed(OUT/'grid.npz',sums=blocks,line=line,sample_sums=sample_sums)
    return totals
def table(records):
    keys=list(records)
    with (OUT/'scores.csv').open('w',newline='') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow(['case','width_control_m','throw_m','fold_m','channel_m','sx_m','sy_m','sz_m','peak_hz','source',
                         'method','volume_pct','line_pct','final_pct','max_frame_pct','embedding_displacement_pct'])
        for k in keys:
            arg=SHOTS[k]
            for name,m in records[k].items():
                writer.writerow([k,*arg[:4],*(v*32 for v in arg[4:7]),*arg[7:],name,
                                *(round(m[p]*100,7) for p in ['volume','line','last','worst','latent'])])
def frame_energy(key):
    frames=np.memmap(work/key/'fields.bin',dtype='<f4',mode='r',shape=(30,3,96,128,128))
    return np.array([np.sum(frame[:,:80,16:112,16:112].astype(float)**2) for frame in frames])

def collect(keys):
    scores={};lines={}
    for k in keys:
        scores[k],arr=harvest(k)
        lines[k+'_energy']=frame_energy(k)
        for label,a in arr.items():lines[k+'_'+label]=a[:,-1]
        print(k,*(f"{m['volume']*100:.4f}" for m in scores[k].values()))
    table(scores)
    (OUT/'scores.json').write_text(json.dumps(scores,indent=1)+'\n')
    np.savez_compressed(OUT/'lines.npz',**lines)

def collect_grids():
    results=refine()
    print('grid',results)
    (OUT/'grid.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':
    collect([k for k in SHOTS if k[0]!='T'])
    collect_grids()
