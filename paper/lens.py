"""Secondary diagnostic. Predict the effect of adding a buried salt lens.

Run python paper/lens.py --collect after transfer/src/reflector.py for new
forecasts. Without options, replay the compact archive and rebuild the figure.
The --check route only verifies the saved data and statistics.
"""
import argparse
from pathlib import Path
import json
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'transfer'/'src'))
from cases3d import WORK, OUT, grid, spec, prepare, InputShot, force, materials
from reflector import lens, pair
from predict import native, load_model

KEYS = ['X01', 'X05', 'X09']
MODELS = ['base', 'field', 'jepa', 'modal_ema']
PAPER = HERE/'results'
ARCHIVE = PAPER/'lens-lines.npz'
REPORT = PAPER/'lens-response.json'
FIGURE = PAPER/'lens-response.pdf'


def collect():
    import modal
    results = {}
    models = {m: load_model(m) for m in MODELS}
    for k in KEYS:
        for state, rock, source, line in (
                ('A', grid(k), WORK/k, 'fine.line'),
                ('B', lens(k), WORK/(k+'-lens'), 'out.line')):
            v = spec(k)
            shot = InputShot(k, rock, materials(k), tuple(v['xyz_m']), v['hz'], *force(k))
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                d = Path(tmp)
                prepare(shot, d)
                for f in ('case.txt','force.txt','rock.bin'):
                    if (d/f).read_bytes() != (source/f).read_bytes():
                        raise ValueError('Reference input mismatch '+k+' '+state+' '+f)
                for m, model in models.items():
                    print('Predicting', k, state, m, flush=True)
                    if m == 'modal_ema':
                        predicted = modal.predict_line(model, shot)
                    else:
                        _, predicted, _ = native(d, m, model)
                    results[f'{k}_{m}_{state}'] = predicted
                results[f'{k}_ref_{state}'] = np.fromfile(source/line, '<f4').reshape(140,96)
    stats(results)
    np.savez_compressed(ARCHIVE, **results)


def sensitivity(delta, prediction):
    ref = np.linalg.norm(delta)
    amp = np.linalg.norm(prediction)
    return dict(relative_error=float(np.linalg.norm(prediction-delta)/ref),
                gain=float(amp/ref),
                cosine=float(np.sum(delta*prediction)/(ref*amp)) if amp else None)


def stats(data):
    baselines = json.loads((OUT/'reflector.json').read_text())
    scores = {}
    with np.load(OUT/'observations.npz', allow_pickle=False) as obs:
        for k in KEYS:
            sides = {}
            for m in ['ref', *MODELS]:
                A, B = [data[f'{k}_{m}_{state}'].astype('d') for state in ('A','B')]
                if A.shape != (140,96) or A.shape != B.shape or not np.isfinite([A,B]).all():
                    raise ValueError('Invalid record')
                prior = obs[k+'_ref' if m == 'ref' else f'{k}_{m}_line']
                np.testing.assert_allclose(A, prior, atol=1e-6, rtol=1e-5)
                sides[m] = A, B
            np.testing.assert_array_equal(*sides['modal_ema'])
            scores[k] = {}
            for window, i in [('line',0), ('line_late',80)]:
                A, B = (u[i:] for u in sides['ref'])
                bounds = pair(A, B)
                for term,x in bounds.items():
                    np.testing.assert_allclose(x, baselines[k][window][term], rtol=1e-8)
                results = dict(paired_floor=bounds['floor'])
                for m in MODELS:
                    a,b = sides[m]
                    results[m] = sensitivity(B-A, b[i:]-a[i:])
                scores[k][window] = results
    return scores


def draw(data):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    c = Canvas(str(FIGURE), pagesize=(458,213), invariant=1)
    c.setTitle('Secondary diagnostic of the response to a buried salt lens')
    ink, teal, rust, grey = '#122e44', '#007665', '#ab4a24', '#455d6d'
    def label(x,y,t,size=8,fill=ink,bold=False,align='left'):
        c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
        c.setFillColor(HexColor(fill))
        {'left': c.drawString,'mid': c.drawCentredString,'right': c.drawRightString}[align](x,y,t)
    def edge(x,y,u,v,shade=grey,width=.5):
        c.setStrokeColor(HexColor(shade))
        c.setLineWidth(width)
        c.line(x,y,u,v)
    def field(x,y,w,h,codes,palette):
        # Consecutive values in each row become one vector rectangle.
        rows,cols = codes.shape
        for i,row in enumerate(codes):
            cuts=np.r_[0,1+np.flatnonzero(np.diff(row)),cols]
            for l,r in zip(cuts[:-1],cuts[1:]):
                c.setFillColor(palette[row[l]])
                c.rect(x+w*l/cols,y-h*(i+1)/rows,
                       (r-l)*w/cols+(.5 if r<cols else 0), h/rows+(.5 if i else 0),0,1)
        c.setLineWidth(.42)
        c.setStrokeColor(HexColor('#a6bcc5'))
        c.rect(x,y-h,w,h,1,0)
    def section_letter(x,tag,name,second):
        label(x,202,tag,9,teal,True)
        label(x+12,202,name,9,ink,True)
        label(x,189,second,7.8,grey)
    def xticks(x,bottom,w):
        for val in [0,1.5,3]:
            p=x+w*(val+.016)/3.072
            edge(p,bottom,p,bottom-2)
            label(p,bottom-10,'%g'%val,7.6,grey,align='mid')

    k='X01'
    x,y,z=spec(k)['xyz_m']
    left,top=26,179
    w,h=115.2,96
    section_letter(left,'A','Altered medium','Section at Y = 1.248 km')
    rock= lens(k)[:,y//32,:]
    palette=[HexColor(p) for p in ('#91b6cc','#66879b','#cae1dd','#a5bdc7','#46718a',
                                   '#81b6b1','#a1a2ab','#55697a','#34495a','#ffc453')]
    field(left,top,w,h,rock,palette)
    xticks(left,top-h,w)
    for depth in [0,1,2,2.5]:
        yy=top-h*(depth+.016)/2.56
        edge(left-2,yy,left,yy)
        label(left-3,yy-2.6,'%g'%depth,7.6,grey,align='right')
    c.saveState()
    c.translate(6,top-h/2)
    c.rotate(90)
    label(0,0,'Depth (km)',8,grey,align='mid')
    c.restoreState()
    label(left+w/2,top-h-21,'X (km)',8,grey,align='mid')
    rx=left+w*(x+16)/3072
    ry=top-h*(160+16)/2560
    sy=top-h*(z+16)/2560
    def source(xx,yy):
        c.setFillColor(HexColor(ink))
        c.setStrokeColor(HexColor('#ffffff'))
        c.setLineWidth(.8)
        c.circle(xx,yy,2.8,1,1)
    c.setDash(3,1.4)
    edge(left,ry,left+w,ry,'#ffffff',1.2)
    c.setDash()
    source(rx,sy)
    source(29,48)
    label(38,45,'Source at 384 m depth',7.8)
    c.setFillColor(palette[9])
    c.rect(26,32,6,6,0,1)
    label(38,32,'Salt lens',7.8)
    c.setDash(3,1.4)
    edge(25,22,34,22,ink,1.1)
    c.setDash()
    label(38,19,'Projected receivers',7.8)

    # The diverging palette is fixed before displaying the amplified residual.
    def delta(m):
        return data[k+'_'+m+'_B'].astype('d')-data[k+'_'+m+'_A'].astype('d')
    ref,est = delta('ref'),delta('jepa')
    arr=(ref,est,20*(est-ref))
    scale=max(.25,np.ceil(max(np.max(abs(f)) for f in arr)*100)/100)
    shades=np.linspace(-1.,1.,257)[:,None]
    rgb=np.rint([251,248,239]+np.maximum(shades,0)*[-76,-182,-207]+
                np.maximum(-shades,0)*[-239,-167,-113]).astype(int)
    colours=[HexColor('#%02x%02x%02x'%tuple(p)) for p in rgb]
    gx,gw,gh=181,81,122
    for j,(t,title,detail) in enumerate([
            ('B','Reference','FD change'),('C','Spatial JEPA','Predicted change'),
            ('D','Error × 20','(C minus B) × 20')]):
        xx=gx+95*j
        section_letter(xx,t,title,detail)
        field(xx,top,gw,gh,np.rint(128*(1+arr[j]/scale)).astype(int),colours)
        xticks(xx,top-gh,gw)
        for time in [-.8,0,.8,1.4,2.0]:
            ytick=top-gh*(time+.79)/2.8
            if j==0:
                edge(xx-2,ytick,xx,ytick)
                label(xx-4,ytick-2.6,'%g'%time,7.5,grey,align='right')
            if time==.8:
                c.setDash(2.5,2)
                edge(xx,ytick,xx+gw,ytick,ink,.6)
                c.setDash()
        label(xx+gw/2,top-gh-21,'X (km)',7.8,grey,align='mid')
    c.saveState()
    c.translate(157,top-gh/2)
    c.rotate(90)
    label(0,0,'Time (s)',8,grey,align='mid')
    c.restoreState()
    label(181,16,'Vertical displacement change',8,ink,True)
    label(181,5,'Simulation units',7.5,grey)
    field(318,23,134,7,np.arange(257)[None,:],colours)
    for xx,t in [(318,'-%.2f'%scale),(385,'0'),(452,'+%.2f'%scale)]:
        label(xx if xx!=452 else 448,6,t,7.7,ink,align='mid')
    c.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--collect',action='store_true')
    group.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.collect:
        PAPER.mkdir(parents=True,exist_ok=True)
        collect()
    with np.load(ARCHIVE,allow_pickle=False) as data:
        scores=stats(data)
        if not args.check:
            REPORT.write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')
            draw(data)
        else:
            saved=json.loads(REPORT.read_text())
            for k,row in scores.items():
                for part,v in row.items():
                    d=saved[k][part]
                    np.testing.assert_allclose(d['paired_floor'],v['paired_floor'])
                    for m in MODELS:
                        for metric,a in v[m].items():
                            if a is None:
                                if d[m][metric] is not None:raise ValueError('Expected undefined cosine')
                            else:np.testing.assert_allclose(a,d[m][metric],rtol=1e-9,atol=1e-12)
            print('Verified original predictions, paired bounds and all lens-change diagnostics.')


if __name__=='__main__':
    main()
