"""Select rank on V only, freeze settings, score independent Ricker runs."""
import csv,json,time
from cases import OUT,WORK,SHOTS,TEST,VALID
from transition import *

RANKS=(12,20,24,28,32,36,40,48)
# V1 development motivated an 800 ms horizon and a smooth end of the
# identification record. The decoder and the convolution use untapered data.
HORIZON=40
TAPER=.36
TARGET=.001

def probe(key):
    p=WORK/key
    return (np.memmap(p/'probe-vol.f32','<f4','r',shape=(N,M)),
            np.fromfile(p/'probe-line.f32','<f4').reshape(N,96))

def truth(key,extra=False):
    p=WORK/key
    tag='doublet-' if extra else ''
    return (np.memmap(p/(tag+'volume.f32'),'<f4','r',shape=(70,M)),
            np.fromfile(p/(tag+'line.f32'),'<f4').reshape(NT,96))

def source(key,extra=False):
    if extra:return drive(1.7,.037)-.55*drive(1.8,.217)
    return drive(SHOTS[key][7])

def train(vol,line,r):
    """No prediction target, frequency or test trace is accepted as input."""
    grams=statistics(vol,line)
    v=subspace(grams,HORIZON,.5,TAPER)[0][:,:r].copy()
    a,b=operator(v)
    return dict(a=a,b=b,decoder=v.T@line,v=v),grams

def select():
    result={str(r):{} for r in RANKS}
    for k in VALID:
        h,l=probe(k)
        y,g=truth(k)
        w=source(k)
        v=subspace(statistics(h,l),HORIZON,.5,TAPER)[0]
        for rank in RANKS:
            x=v[:,:rank]
            z=roll(*operator(x),w)
            # Projection is associated this way only for validation sweeps.
            vol=((z[1::2]@x.T).astype('f')@h)
            result[str(rank)][k]=[relative(z@(x.T@l),g),relative(vol,y)]
    for r in RANKS:
        print(r,'worst validation %',100*np.max(list(result[str(r)].values()),axis=0))
    rank=next(r for r in RANKS if np.max(list(result[str(r)].values()))<=TARGET)
    (OUT/'ranks.json').write_text(json.dumps(dict(rank=rank,limit=TARGET,order=['line','volume'],
        grid=result),indent=2)+'\n')
    return rank

def energies(x,y):
    def energy(a):
        return np.einsum('ij,ij->i',a,a,dtype=np.float64)
    return np.stack([energy(x.astype(float)-y),energy(y)])

def ratio(e):
    return float(np.sqrt(e[0].sum()/e[1].sum()))

def metrics(pred,actual,energy):
    p=pred.astype(float);q=actual.astype(float)
    fp=np.fft.rfft(p,axis=0);fq=np.fft.rfft(q,axis=0)
    f=np.fft.rfftfreq(NT,DT)
    band=(f>=.5)&(f<=5.)
    phase=np.angle(fp[band]*fq[band].conj())
    weight=abs(fq[band])**2
    return dict(line=relative(p,q),volume=ratio(energy),
        line_late=relative(p[80:],q[80:]),volume_late=ratio(energy[:,40:]),
        rms_ratio=float(np.linalg.norm(p)/np.linalg.norm(q)),
        phase_rms_deg=float(np.rad2deg(np.sqrt(np.average(phase**2,weights=weight)))),
        cosine=float(np.sum(p*q)/(np.linalg.norm(p)*np.linalg.norm(q))),
        worst_trace=float(np.max(np.linalg.norm(p-q,axis=0)/np.linalg.norm(q,axis=0))))

def evaluate():
    r=select()
    records,archive,models,panels={},{},{},{}
    for k in TEST:
        h,l=probe(k)
        start=time.perf_counter()
        model,grams=train(h,l,r)
        a,b,v=model['a'],model['b'],model['v']
        c=v.T.astype('f')@h
        fit_time=time.perf_counter()-start
        for name,m in model.items():models[k+'_'+name]=m
        if k=='R1':
            # The full spatial decoder for one case is shipped for offline use.
            np.save(OUT/'R1-decoder.npy',c)
        else:
            np.save(WORK/k/'decoder.npy',c)
        archive[k+'_probe']=l
        archive[k+'_gram']=np.stack(grams)
        archive[k+'_fit_s']=fit_time
        archive[k+'_probe_s']=np.loadtxt(WORK/k/'probe.seconds')
        for extra in ([False,True] if k=='R1' else [False]):
            tag='doublet' if extra else k
            y,g=truth(k,extra)
            w=source(k,extra)
            state=roll(a,b,w)
            vol=state[1::2].astype('f')@c
            line=state@model['decoder']
            q=taps(w)
            archive[tag+'_truth']=g
            archive[tag+'_latent']=line
            archive[tag+'_conv']=q@l
            archive[tag+'_latent_energy']=energies(vol,y)
            archive[tag+'_conv_energy']=energies(q[1::2].astype('f')@h,y)
            records[tag]={}
            for method in ('latent','conv'):
                records[tag][method]=metrics(archive[tag+'_'+method],g,archive[tag+'_'+method+'_energy'])
            if not extra:
                args=SHOTS[k]
                sy=int(round(args[5]/2))
                for name,arr in [('prediction',vol),('reference',y)]:
                    panels[k+'_'+name]=arr.reshape(70,39,48,48,3)[:,:,sy,:,2].copy()
                # Ablate predictive context with an otherwise identical rank and taper.
                v0=subspace(grams,0,.5,TAPER)[0][:,:r]
                u=roll(*operator(v0),w)
                archive[k+'_instant']=u@(v0.T@l)
                records[tag]['instant_line']=relative(archive[k+'_instant'],g)
            print(tag, 'latent / convolution, percent (line,volume)',*[tuple(round(100*records[tag][m][e],6) for e in ('line','volume')) for m in ('latent','conv')],flush=True)
    np.savez_compressed(OUT/'models.npz',**models)
    np.savez_compressed(OUT/'measurements.npz',**archive)
    np.savez_compressed(OUT/'sections.npz',**panels)
    fields=list(records['R1']['latent'])
    medians={m:{e:float(np.median([records[k][m][e] for k in TEST])) for e in fields}
             for m in ('latent','conv')}
    data=dict(rank=r,units='Norm errors are fractions. Phases in degrees. Doublet excluded from medians.',
              tests=TEST,records=records,medians=medians)
    (OUT/'scores.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with (OUT/'scores.csv').open('w',newline='') as file:
        wr=csv.writer(file,lineterminator='\n')
        wr.writerow(['shot','method']+fields)
        for k,record in records.items():
            for m in ('latent','conv'):
                wr.writerow([k,m]+[record[m][e] for e in fields])
    print('Medians',medians)

if __name__=='__main__':evaluate()
