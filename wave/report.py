"""Rescore saved latent rollouts against matched controls; never trains or times a model."""
import argparse
from contextlib import ExitStack
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'transfer/src'))
from score import metrics

OUT = HERE/'results'
OLD = ROOT/'transfer/results'
GROUPS = {'Z': [f'Z{i}' for i in range(1,7)],
          'X': [f'X{i:02d}' for i in range(1,13)],
          'Y': ['Y1','Y2','Y3']}
FAMILIES = {'Z':['carbonate','unconformity','intrusions'],
            'X':['rift','canopy','wedge'], 'Y':['channel']}
LENS = ['X01','X05','X09']
SEEDS = ['jepa27','jepa63','jepa109']
NEW = ['field','jepa','future','pod','random','initial',*SEEDS]
PRIOR = ['fixed','base','field','jepa','fno']
ARCS = {'Z': HERE/'blind/observations.npz', 'X': OLD/'observations.npz',
        'Y': OLD/'depth/fresh.npz'}
COLUMNS = ['split','case','family','method','volume','late','ux','uy','uz',
           'rms_ratio','line','line_late','phase_deg','line_rms_ratio']


def line(a, key):
    x = np.asarray(a[key], dtype=float)
    if x.shape!=(140,96) or not np.isfinite(x).all():
        raise ValueError(f'Invalid receiver array {key}')
    return x


def energies(a, key):
    e = np.asarray(a[key], dtype=float)
    if e.shape!=(3,70,3) or not np.isfinite(e).all() or (e<0).any():
        raise ValueError(f'Invalid energy array {key}')
    return e


def paired(shots, groups, rows, candidate, other, split):
    """Compare on the identical cases before taking medians. Positive favors candidate."""
    def get(name, key):
        return np.array([rows[k,name][key] for k in shots])
    gains = 100*(1-get(candidate,'volume')/get(other,'volume'))
    result = dict(median_pct=float(np.median(gains)), wins=int((gains>0).sum()),
                  per_shot_pct=dict(zip(shots,gains.tolist())),
                  family_median_pct=dict(zip(groups,np.median(
                      gains.reshape(len(groups),-1),axis=1).tolist())))
    for key in ['late','line','line_late']:
        if key in rows[shots[0],other]:
            result[key+'_median_no_worse'] = bool(
                np.median(get(candidate,key))<=np.median(get(other,key)))
    if split=='Z':
        # Each of three fixed families has two shots. Enumerate all 4^3 ordered
        # within-family bootstrap samples. This conditions on the six cases.
        ids = np.array(list(product((0,1), repeat=6))) + np.repeat([0,2,4],2)
        result['conditional_bootstrap_pct'] = np.percentile(
            np.median(gains[ids],axis=1),[2.5,97.5]).tolist()
    return result


def summarize(split, archive, prior, records):
    cases, families = GROUPS[split], FAMILIES[split]
    new = NEW if split=='Z' else ['field','jepa']
    controls = [m for m in PRIOR if split!='Y' or m!='fixed']
    names = new + ['control_'+m for m in controls]
    values = {}
    for i,k in enumerate(cases):
        ref = line(archive,k+'_ref')
        other_ref = line(prior, k+('_line' if split=='Y' else '_ref'))
        np.testing.assert_allclose(ref,other_ref,rtol=1e-5,atol=1e-6,err_msg=k)
        # Force matching of physical reference energy at every time/component.
        source = energies(prior,k+('_base_energy' if split=='Y' else '_base_e'))[0]
        for name in names:
            old = name.startswith('control_')
            a = prior if old else archive
            m = name.removeprefix('control_')
            stem = k+'_'+m
            e = energies(a,stem+('_energy' if split=='Y' and old else '_e'))
            np.testing.assert_allclose(e[0],source,rtol=1e-5,atol=1e-16,err_msg=stem)
            pred = None if m=='fno' else line(a,stem+'_line')
            v = metrics(e,other_ref if old else ref,pred)
            values[k,name] = v
            family = families[i*len(families)//len(cases)]
            records.append(dict(split=split,case=k,family=family,method=name,**v))
    med = {m:{key:float(np.median([values[k,m][key] for k in cases]))
              for key in values[cases[0],m]} for m in names}
    pairs = {}
    for first in (['jepa','field',*SEEDS] if split=='Z' else ['jepa','field']):
        for m in names:
            if m!=first and (first=='jepa' or m in ('field','initial','future') or m.startswith('control_')):
                pairs[first+'_vs_'+m] = paired(cases,families,values,first,m,split)
    result = dict(cases=cases, medians=med, pairs=pairs)
    if split=='Z':
        q = pairs['jepa_vs_field']
        checks = dict(median_gain_at_least_5pct=q['median_pct']>=5.,
                      positive_every_family=min(q['family_median_pct'].values())>0,
                      late_no_worse=q['late_median_no_worse'],
                      line_no_worse=q['line_median_no_worse'])
        result['primary_accuracy_checks'] = checks
        result['primary_accuracy_pass'] = all(checks.values())
    return result


def lens(archive, previous):
    """Difference between two receiver predictions versus the FD difference."""
    out = {}
    for k in LENS:
        a,b = [line(archive,tag+'_ref') for tag in (k,k+'-lens')]
        for state,v in [('A',a),('B',b)]:
            np.testing.assert_allclose(v,line(previous,k+'_ref_'+state),rtol=1e-5,atol=1e-6)
        out[k] = {}
        for name in ['field','jepa','control_base','control_field','control_jepa','control_modal_ema']:
            if name.startswith('control_'):
                prefix=k+'_'+name.removeprefix('control_')+'_'
                diff=line(previous,prefix+'B')-line(previous,prefix+'A')
            else:
                diff=line(archive,k+'-lens_'+name+'_line')-line(archive,k+'_'+name+'_line')
            out[k][name]={}
            for metric,start in [('line',0),('line_late',80)]:
                delta=(b-a)[start:]
                pred=diff[start:]
                denom=np.linalg.norm(delta)
                if denom<=0:raise ValueError('No lens response for '+k)
                out[k][name][metric]=float(np.linalg.norm(pred-delta)/denom)
                out[k][name][metric+'_gain']=float(np.linalg.norm(pred)/denom)
    return out


def replay():
    records = []
    with ExitStack() as stack:
        def load(path):
            return stack.enter_context(np.load(path,allow_pickle=False))
        a = load(OUT/'forecast.npz')
        data = {s:summarize(s,a,load(ARCS[s]),records) for s in GROUPS}
        data['lens'] = lens(a,load(ROOT/'paper/results/lens-lines.npz'))
    return data,records


def figure(path,data):
    """One-page descriptive chart. Percentages in panels A, B and C use different denominators."""
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    c=Canvas(str(path),pagesize=(612,792),invariant=1)
    c.setTitle('Elastic wave propagation | Predictions and matched controls')
    ink, muted, teal, rust, blue = '#102f45','#475f70','#007161','#aa4724','#3272a2'
    hair, pale, track = '#c1d2d9','#edf7f4','#ebf0f3'
    def text(x,y,value,size=9,color=ink,bold=False,align='l'):
        c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        c.setFillColor(HexColor(color))
        {'l':c.drawString,'r':c.drawRightString,'c':c.drawCentredString}[align](x,792-y,str(value))
    def rect(x,y,w,h,col):
        c.setFillColor(HexColor(col))
        c.rect(x,792-y-h,w,h,stroke=0,fill=1)
    def edge(x,y,x2,y2,col=hair,width=.7):
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(width)
        c.line(x,792-y,x2,792-y2)
    def circle(x,y,col):
        c.setFillColor(HexColor(col))
        c.circle(x,792-y,3.1,stroke=0,fill=1)
    def title(y,tag,name):
        edge(38,y,574,y)
        text(38,y+21,tag,13,teal,True)
        text(60,y+21,name,13,ink,True)
    def percent(x):
        return f'{100*x:.3f}'
    z = data['Z']
    med = z['medians']
    q = z['pairs']['jepa_vs_field']
    text(38,34,'TRANSFER TEST     /     3D ELASTIC WAVES',9,teal,True)
    text(574,34,'SYNTHETIC VTI MEDIA',9,muted,True,'r')
    text(38,65,'Does the JEPA target improve propagation?',21,ink,True)
    text(38,84,'Structured recurrence and reduced solvers on six shots across three geological families.',10,muted)
    title(101,'A','Displacement error on the six new shots')
    text(38,139,'Medians of relative norms (%) against the direct simulation. Lower is better.',9,muted)
    table=[('jepa','Structured / JEPA'),('field','Structured / waveform'),
           ('future','Direct future target'),('pod','POD target'),('random','Random target'),
           ('initial','Initial model'),('control_fixed','Fixed reduced FD'),('control_base','Tuned reduced FD'),
           ('control_field','Reduced FD / waveform'),('control_jepa','Reduced FD / JEPA'),
           ('control_fno','Tuned FD + temporal FNO')]
    vmax=max(med[m]['volume'] for m,_ in table)
    for x,label in [(38,'Method'),(190,'Volume error')]:text(x,158,label,8.5,muted,True)
    for x,label in [(412,'Volume'),(493,'Late volume'),(573,'Receiver line')]:
        text(x,158,label,8.5,muted,True,'r')
    for i,(m,label) in enumerate(table):
        y=177+16*i+(7 if i>=6 else 0)
        col=teal if i==0 else blue if i==1 else muted
        if i==0:rect(34,y-11,544,15,pale)
        if i==6:edge(38,y-15,574,y-15)
        text(38,y,label,9,col,i<2)
        rect(190,y-7,155,6,track)
        rect(190,y-7,155*med[m]['volume']/max(vmax,1e-15),6,col)
        for x,key in [(412,'volume'),(493,'late'),(573,'line')]:
            text(x,y,percent(med[m][key]) if key in med[m] else 'n/a',9,col,i<2,'r')
    text(38,365,'Late volume covers (0.8, 2.0] s. The Fourier correction predicts the volume only.',8.5,muted)
    title(381,'B','Paired change from waveform training to JEPA')
    text(38,419,'Per-shot reduction in volume error (%) at fixed architecture. Positive values favor JEPA.',9,muted)
    x0=309
    scale=123/max(1.e-8,max(map(abs,q['per_shot_pct'].values())))
    edge(x0,441,x0,529,muted)
    text(186,436,'Waveform better',8.5,rust,True)
    text(x0,436,'0',8.5,ink,True,'c')
    text(432,436,'JEPA better',8.5,teal,True,'r')
    text(574,436,'Reduction (%)',8.5,muted,True,'r')
    for i,k in enumerate(GROUPS['Z']):
        y=451+i*15
        v=q['per_shot_pct'][k]
        col=teal if v>=0 else rust
        text(38,y,k,9,ink,True)
        text(62,y,FAMILIES['Z'][i//2].capitalize(),9,muted)
        edge(186,y-3,432,y-3,track)
        edge(x0,y-3,x0+v*scale,y-3,col,1.6)
        circle(x0+v*scale,y-3,col)
        text(574,y,f'{v:+.3f}',9,col,True,'r')
    seeds='   /   '.join(f"{z['pairs'][m+'_vs_field']['median_pct']:+.3f}%" for m in SEEDS)
    text(38,547,f"Median reduction {q['median_pct']:+.3f}%    |    JEPA wins {q['wins']}/6 shots",10,ink,True)
    text(38,562,'Median reductions for separate fits with seeds 27, 63 and 109     '+seeds,8.5,muted)
    title(576,'C','Response to adding a buried salt lens')
    text(38,614,'Error relative to the change in the reference receiver gather (%). These three pairs are retrospective.',9,muted)
    names=[('field','Structured / waveform',blue),('jepa','Structured / JEPA',teal),
           ('control_field','Reduced FD / waveform',muted),('control_jepa','Reduced FD / JEPA',muted)]
    high=max(data['lens'][k][m]['line'] for m,_,_ in names for k in LENS)
    for j,k in enumerate(LENS):
        x=187+j*133
        text(x,635,k,9,ink,True)
        for i,(m,label,col) in enumerate(names):
            y=652+i*16
            v=data['lens'][k][m]['line']
            if not j:text(38,y,label,9,col,i<2)
            rect(x,y-7,72,6,track)
            rect(x,y-7,72*v/max(high,1.e-15),6,col)
            text(x+113,y,f'{100*v:.2f}',9,col,i<2,'r')
    text(38,720,'The earlier independent oscillators predicted no change, giving 100% change error in every pair.',8.5,muted)
    edge(38,740,574,740)
    text(38,758,'The primary accuracy rule requires a 5% median paired reduction, positive reductions by family',8.6,muted)
    text(38,770,'and no increase in median late volume or receiver error. Runtime is evaluated separately.',8.6,muted)
    c.showPage()
    c.save()


def compare(actual, expected):
    if isinstance(expected,dict):
        if set(actual)!=set(expected): raise ValueError('Keys differ')
        for key in expected: compare(actual[key],expected[key])
    elif isinstance(expected,list) and expected and isinstance(expected[0],str):
        if actual!=expected: raise ValueError('Case ordering differs')
    elif isinstance(expected,(str,bool)):
        if actual!=expected: raise ValueError('Label or decision differs')
    else:
        np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Verify JSON and CSV without changing files')
    args=parser.parse_args()
    data,records=replay()
    summary=OUT/'summary.json'
    scores=OUT/'scores.csv'
    if args.check:
        compare(data,json.loads(summary.read_text()))
        with scores.open(newline='') as file:
            saved=list(csv.DictReader(file))
        if len(records)!=len(saved):raise ValueError('Row count differs')
        for new,old in zip(records,saved):
            compare(new,{k:(v if k in COLUMNS[:4] else float(v)) for k,v in old.items() if v!=''})
        print('Verified all archived scores, gains, decision checks and lens differences.')
    else:
        summary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        with scores.open('w',newline='') as file:
            writer=csv.DictWriter(file,COLUMNS,lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
        figure(OUT/'comparison.pdf',data)
        print(len(records),'case-method scores written to',OUT)


if __name__=='__main__':
    main()
