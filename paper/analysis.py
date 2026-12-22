"""Matched comparisons and retrospective analyses for the main article."""
import csv
import json
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from spectrum import SOURCE, RESULTS, TRANSFER, SHOTS, validate


def load(name):
    return json.loads((TRANSFER/name).read_text())


def tex_table(file, head, rows):
    assert all(len(row)==len(head) for row in rows)
    lines=[' & '.join(r'\hd{%s}'%h for h in head)+r'\\',r'\midrule']
    lines.extend(' & '.join(map(str,row))+r'\\' for row in rows)
    (RESULTS/file).write_text('\n'.join(lines)+'\n')


def figure(omit,keep,control):
    W,H=458,159
    c=Canvas(str(RESULTS/'basis.pdf'),pagesize=(W,H),invariant=1)
    ink,grey,red,teal,grid='#122e44','#496378','#af4726','#007665','#ccdbe0'
    def text(x,y,t,color=ink,align='left',b=False,size=8):
        c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
        c.setFillColor(HexColor(color))
        {'left':c.drawString,'right':c.drawRightString,'mid':c.drawCentredString}[align](x,y,str(t))
    def line(x,y,u,v,col=grid,w=.5):
        c.setStrokeColor(HexColor(col)); c.setLineWidth(w); c.line(x,y,u,v)
    def dot(x,y,color,r):
        c.setFillColor(HexColor(color)); c.circle(x,y,r,stroke=0,fill=1)
    x=lambda k:31+23.7*(k-11)
    y=lambda t:25+(t-1.5)*35
    text(0,147,'Median minimum error (%)',ink,b=True,size=9)
    for u,col,t in [(207,red,'Without mean'),(299,teal,'With mean')]:
        line(u,150,u+13,150,col,1.5)
        dot(u+6.5,150,col,2)
        text(u+18,147,t,col,b=True)
    for v in np.arange(1.5,4.51,.5):
        line(29,y(v),x(24),y(v))
        text(23,y(v)-2.5,f'{v:.1f}',grey,'right')
    c.setDash(3,2)
    line(x(11),y(control),x(24)+7,y(control),ink,1)
    line(x(16),y(1.5),x(16),y(4.5),grey,.65)
    c.setDash()
    text(x(16),134,'Tested K = 16',grey,'mid',b=True,size=7.5)
    for vals,col,hi in [(omit,red,20),(keep,teal,15)]:
        for k in range(11,25):
            if k>11:line(x(k-1),y(vals[k-1]),x(k),y(vals[k]),col,1.5)
            dot(x(k),y(vals[k]),col,3.1 if k==hi else 1.65)
    for k in range(11,25):
        text(x(k),13,k,ink if k==16 else grey,'mid',k==16)
    text(183,1,'Oscillator pairs retained, K',ink,'mid',True)
    text(352,118,'First K below control',ink,b=True)
    text(352,105,'20 without mean',red,b=True)
    text(352,93,'15 with mean',teal,b=True)
    text(352,y(control)+3,'Spatial field control',ink,b=True)
    text(352,y(control)-8,f'{control:.3f}% measured',ink)
    text(352,31,'Lower is better',grey)
    c.save()


def main():
    energy=validate(json.loads(SOURCE.read_text()))
    cap=energy/energy.sum(1,keepdims=True)
    with (TRANSFER/'scores.csv').open() as f:
        scores={(r['case'],r['method']):r for r in csv.DictReader(f)}
    def column(m,col='volume'):
        return np.array([float(scores[k,m][col]) for k in SHOTS])
    field=column('field')
    control=float(np.median(field))
    # Real Fourier pairs exclude the special DC and Nyquist bins.
    curves={}
    for mean in (False,True):
        candidates=[]
        for k in range(35):
            omitted=cap[:,k+1:].sum(1)+(0 if mean else cap[:,0])
            candidates.append(np.sqrt(omitted))
        curves[mean]=np.array(candidates)
    floor=curves[False][16]
    # Allow any K of the 34 pairs per shot common across sites and channels.
    best16=np.sqrt(1-np.sort(cap[:,1:35],axis=1)[:,-16:].sum(1))
    np.testing.assert_allclose(best16,floor,atol=1e-12)
    medians={b:np.median(row,axis=1) for b,row in curves.items()}
    minima=[int(np.flatnonzero(medians[b]<control)[0]) for b in [False,True]]
    assert minima==[20,15], 'Revise paper and figure for different results'
    figure(100*medians[False],100*medians[True],100*control)
    names=['field','jepa','base','fno']
    stats={'per_shot_temporal_bound':dict(zip(SHOTS,floor)),
           'temporal_median_by_K':{'with_mean':medians[True].tolist(),'without_mean':medians[False].tolist()},
           'floor_above_comparator':{m:int((floor>column(m)).sum()) for m in names},
           'upper_bound_gain_pct_vs_field':float(np.median(100*(1-floor/field)))}
    for m in ('modal_field','modal_ema','modal_jepa','modal_future'):
        assert np.all(column(m)>=floor)
    # One nonnegative scalar per predicted shot. No shift or local adaptation.
    cases={q['key']:q for q in load('cases.json')}
    deep=np.array([cases[k]['xyz_m'][2]>480 for k in SHOTS])
    mask={'All X shots':np.ones(12,bool),'256--480 m':~deep,'Deeper than 480 m':deep}
    e=column('modal_ema')
    g=column('modal_ema','rms_ratio')
    c=(1+g**2-e**2)/(2*g)
    assert np.max(abs(c))<=1+1.e-9
    a=np.maximum(c,0)/g
    optimal=np.sqrt(1-np.maximum(c,0)**2)
    assert np.all(optimal<=e+1.e-9)
    # Independently verify the scaled residual from stored frame norms.
    with np.load(TRANSFER/'observations.npz') as ar:
        for k,coef,target in zip(SHOTS,a,optimal):
            ref,pred,res=ar[k+'_modal_ema_e']
            err=np.sum((1-coef)*ref+(coef**2-coef)*pred+coef*res)
            np.testing.assert_allclose(err/ref.sum(),target**2,rtol=1e-9)
    stats['alignment']={k:dict(error=u,gain=v,cosine=w,optimal_scalar=t,optimal_error=p)
                        for k,u,v,w,t,p in zip(SHOTS,e,g,c,a,optimal)}
    groups={label:[float(np.median(x[s])) for x in [e,g,c,optimal]] for label,s in mask.items()}
    stats['alignment_medians']=groups
    tex_table('alignment.tex',['Source depth','Shots','Raw error','RMS ratio','Cosine','Best gain error'],
              [[label,int(mask[label].sum()),f'{100*u:.2f}',f'{v:.3f}',f'{w:.3f}',f'{100*p:.2f}']
               for label,(u,v,w,p) in groups.items()])
    med=load('summary.json')['medians']
    bench=load('bench.json')['cases']
    labels={'fine':'Reference FD','fixed':'Fixed reduced FD','base':'Tuned reduced FD',
            'field':'Spatial, waveform','jepa':'Spatial, JEPA','fno':'Tuned FD + temporal FNO',
            'modal_field':'Modal, waveform','modal_ema':'Modal, JEPA'}
    def sec(m):
        return np.array([np.median(row[m]) for row in bench.values()])
    rows=[]
    for m,l in labels.items():
        if m in ['jepa','modal_ema']:l=r'\rowcolor{mist}\hd{'+l+'}'
        def pct(metric):
            if m=='fine' or metric not in med[m]:return '---'
            v=np.median(column(m,metric))
            np.testing.assert_allclose(v,med[m][metric],rtol=1.e-9)
            return f'{100*v:.3f}' if v<.1 else f'{100*v:.2f}'
        rows.append([l,pct('volume'),pct('late'),pct('line'),f'{np.median(sec(m)):.3f}',
                     f'{np.median(sec("fine")/sec(m)):.2f}'])
    tex_table('main.tex',['Method','Volume','Late','Line','Seconds','Speedup'],rows)
    lens=json.loads((RESULTS/'lens-response.json').read_text())
    rows=[]
    for k,data in lens.items():
        entry=data['line']
        late=data['line_late']
        rows.append([k,f"{100*entry['paired_floor']:.2f}",f"{100*late['paired_floor']:.2f}",
                     *[f"{100*entry[m]['relative_error']:.2f}" for m in ['modal_ema','base','field','jepa']]])
    tex_table('response.tex',['Pair','Floor','Late floor','Modal JEPA','Tuned FD','Spatial field','Spatial JEPA'],rows)
    (RESULTS/'diagnostics.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print('Oracle limits (%), K = 16',medians[False][16]*100, medians[True][16]*100)
    print('Shots excluded by time span',stats['floor_above_comparator'])
    print('Best possible paired gain (%)',stats['upper_bound_gain_pct_vs_field'])


if __name__=='__main__':main()
