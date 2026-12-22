"""Build the experimental report from measured archives and saved scores."""
from pathlib import Path
import json
import numpy as np
from reportlab.lib.utils import ImageReader
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
load=lambda k:json.loads((OUT/(k+'.json')).read_text())
navy, ink, gray = '#113547', '#1B3947', '#45606E'
teal, blue, red = '#006D63', '#285A90', '#AE4527'
mist, line, mint, cream = '#F0F5F7', '#C2D3D8', '#E5F4EF', '#FCF1E9'
repo = 'https://github.com/tamiminaser/seismic-jepa/blob/main/'
C = Canvas(str(HERE/'Recurrent-JEPA.pdf'), pagesize=(612,792), invariant=1)
C.setTitle('JEPA for seismic forward modeling | A recurrent test in homogeneous 3D media')
C.setAuthor('Seismic JEPA research project')
y=0
L=46
R=566
W=520
def text(x,t,s,size=10,color=ink,bold=False,align='l',face=None):
    face=face or ('Helvetica-Bold' if bold else 'Helvetica')
    C.setFont(face,size)
    C.setFillColor(HexColor(color))
    low=x-C.stringWidth(str(s),face,size)*{'l':0,'r':1,'m':.5}[align]
    assert low>=L-1 and low+C.stringWidth(str(s),face,size)<=R+1, (low,s)
    {'l':C.drawString,'r':C.drawRightString,'m':C.drawCentredString}[align](x,792-t,str(s))
def rect(x,t,w,h,c):
    C.setFillColor(HexColor(c))
    C.rect(x,792-t-h,w,h,stroke=0,fill=1)
def rule(t):
    rect(L,t,W,.65,line)
def url(t,x,r,h,link):
    C.linkURL(link,(x,792-t-h,r,792-t),relative=0,thickness=0)
def start(tag,title,sz=22):
    global y
    num=C.getPageNumber()
    C.bookmarkPage('p'+str(num))
    C.addOutlineEntry(title, 'p'+str(num))
    rect(L,27,13,4,teal)
    text(66,33,'SEISMIC FORWARD MODELING     /     EXPERIMENTAL REPORT',9,teal,True)
    text(R,33,tag.upper(),9,gray,True,'r')
    rule(45)
    text(L,79,title,sz,navy,True)
    y=94
def end():
    print(C.getPageNumber(),round(y))
    assert y<=746,(C.getPageNumber(),y)
    rule(750)
    text(L,768,'21 DEC 2026      /      SEISMIC JEPA     •     RECURRENT STUDY',8.5,gray,True)
    text(R,768,f'{C.getPageNumber():02d}     /     05',9,teal,True,'r')
    C.showPage()
def title(s):
    global y
    y+=16
    text(L,y,s,13.4,navy,True)
    y+=7
def para(s,style='body',gap=9):
    global y
    font,sz,ld,color={'body':('Times-Roman',11.9,15.6,ink),
                      'note':('Helvetica',9.45,12.6,gray),
                      'key':('Helvetica',10.7,14.8,navy),
                      'risk':('Helvetica',10.7,14.8,navy),
                      'lead':('Helvetica',12.1,16.7,navy)}[style]
    pad=11 if style in ['key','risk'] else 0
    p=Paragraph(s,ParagraphStyle('p',fontName=font,fontSize=sz,leading=ld,textColor=HexColor(color)))
    h=p.wrap(W-2*pad,780)[1]
    if pad:
        rect(L,y,W,h+2*pad,mint if style=='key' else cream)
        rect(L,y,2.7,h+2*pad,teal if style=='key' else red)
    p.drawOn(C,L+pad,792-y-h-pad)
    y+=2*pad+h+gap
def table(widths,head,data,left=1,high=(),h=19):
    global y
    assert sum(widths)==W
    for j,row in enumerate([head]+data):
        assert len(row)==len(widths)
        if j==0 or j in high or j%2==0:
            rect(L,y,W,h,navy if j==0 else mint if j in high else mist)
        x=L
        for i,(w,v) in enumerate(zip(widths,row)):
            assert C.stringWidth(str(v),'Helvetica-Bold',9.25)<w-7,(v,w)
            text(x+5 if i<left else x+w-5,y+h/2+3.2,v,9.25,
                 '#FFFFFF' if not j else ink,j==0 or j in high,'l' if i<left else 'r')
            x+=w
        y+=h
    y+=8
def link(label,href):
    global y
    text(L,y+10,label,10.3,teal,True)
    url(y-2,L,L+C.stringWidth(label,'Helvetica-Bold',10.3),16,href)
    y+=18


def image_row(arrays,labels,limit,h,scales=(1,1,1)):
    global y
    w=164
    for i,(a,label) in enumerate(zip(arrays,labels)):
        x=L+i*178
        text(x,y+10,label,10,navy,True)
        z=np.clip(a*scales[i]/limit,-1,1)
        ink_rgb=np.where((z>0)[...,None],np.array([182,59,22]),np.array([15,81,144]))
        color=249+(ink_rgb-249)*np.abs(z)[...,None]
        im=Image.fromarray(np.uint8(color)).resize((656,round(4*h)),Image.Resampling.BILINEAR)
        C.drawImage(ImageReader(im),x,792-y-16-h,width=w,height=h)
        rect(x,y+16,w,.5,line)
        rect(x,y+16+h,w,.5,line)
    y+=h+25

study=load('accuracy')
diag=load('diagnostics')
groups=study['groups']
timing=load('timing')
bench=timing['summary']
checks=load('checks')
ref=load('reference')
arms=dict(jepa='Recurrent JEPA',direct='Direct waveform fit',dmd='DMD with control')
def pct(x,n=3):return f'{100*x:.{n}f}%'
def stat(g,a):return groups[g][a]['median']
def errors(row):return [pct(row[i]) for i in ('volume','late','line')]
def avg(source,arm,k):
    return np.mean([r[k] for a,r in source.items() if a.startswith(arm)])
def tm(arm):return bench[arm+'30_17']['seconds']
j=stat('primary','jepa')
start('01   /   Findings','A recurrent JEPA for 3D elastic waves')
para('Can a model advance an elastic wavefield from rest using only a prescribed force and a small learned state? We tested this first in a homogeneous isotropic solid, where the response is linear in the source.','lead')
para(f'<b>Result at a fixed source location.</b> With a common P-to-S speed ratio, the model matched the 32 m finite-difference calculation to {pct(j["volume"])} median relative error across four held-out shots. All four passed our volume, late-time and receiver targets.','key')
title('What the controls tell us')
table([164,91,91,87,87],['Method','3D error','Late 3D','Line','Time (ms)'],
      [[label,*errors(stat('primary',a)),f'{1000*tm(a):.2f}'] for a,label in arms.items()]+
      [['Finite differences','Reference','Reference','Reference',f"{1000*bench['fd']['seconds']:,.0f}"]],h=22,high=(1,))
para('Errors are relative L2 norms of signed displacements against the finite-difference (FD) output. Each shot averages errors over three learned initializations before taking medians across shots. The deterministic dynamic mode decomposition (DMD) baseline includes the prescribed source as a control. Timings use one initialization.','note')
para('The three models use the same spatial data and advance a 30-dimensional state. The direct loss and conventional reduced model both gave smaller median errors. The acceleration comes from reusing a learned spatial basis and a compact recurrence. This experiment provides no evidence of a speed or accuracy advantage specific to JEPA.')
title('Where the approximation breaks down')
table([224,68,76,76,76],['Test condition','Shots','3D error','Late 3D','Line'],
      [[label,str(n),*errors(stat(g,'jepa'))] for label,n,g in [
       ('Same source site and speed ratio',4,'primary'),('Moved source',2,'offset'),('Changed P-to-S speed ratio',2,'ratio'),('All held-out cases',8,'pooled')]],h=21)
para(f'<b>Transfer remains open.</b> The model missed the targets on all four stress shots. On a separate extension of H1, the error was {pct(avg(diag["extension"],"jepa","volume"),1)} for the 1.2 seconds beyond training. A stable recurrent update does not guarantee accurate continuation.','risk')
link('Code, model weights and reproduction instructions',repo+'recurrent/README.md')
end()

start('02   /   Design','What advances inside the model?')
para('A joint embedding predictive architecture (JEPA) predicts features of observations withheld from its input. Here those observations are future three-component wavefields. The teacher sees those fields only during training.','lead')
title('Build a spatial representation from six shots')
para('The training source sits at (1,536, 1,536, 960) m. The P speed is 3,000 m/s, the S speed 1,700 m/s and the density 2,300 kg/m³. Three orthogonal forces and two Ricker peaks (1.4 and 2.2 Hz) give six simulations. The forces span the directional response of this linear system. A new direction tests superposition within this known basis.')
para('We stack the three directional responses at each instant. Proper orthogonal decomposition (POD) compresses the resulting 140 snapshots to 36 spatial coordinates. Each snapshot includes two receiver samples weighted by six. The first 36 modes are shared by all methods and stored at half precision. The encoder then learns an orthonormal map from 36 to 30 coordinates.')
title('Predict the next state')
para('<b>z(t + 1) = z(t) A + s(t) B</b><br/>The state starts at zero. A is a learned dense 30 × 30 matrix. The four entries of s(t) sample the known force pulse in the current 40 ms interval. B maps them into latent space. No decoded displacement or reference prefix enters this recurrence.','key')
para('For each encoder update, ridge regression fits A and B to one-step predictions of detached teacher features. The outer optimization differentiates through this fit. It penalizes errors from rest and across gaps of 1, 4, 12 and 24 steps, plus reconstruction error. The teacher moves 15% toward the encoder each iteration. A fixed POD encoder gives DMD with control. The matched direct model predicts decoded waveforms in the common POD space.')
title('Decode the requested samples')
para('The source orientation combines three spatial bases. A common velocity factor c changes the time coordinate to c times physical time. The applied frequency becomes the specified frequency divided by c. We scale displacement by 2,300 divided by density and by the square of c. These are explicit similarity assumptions. We use the shear speed to set c.')
para('The dense recurrence is causal. For speed changes, finite-window sinc interpolation reads neighboring states, including later states, for the requested output times. For a moved source we translate the decoder and extend its edges by constant values. The shifted line uses spatial and temporal interpolation. These are offline readouts.','note')
link('Training implementation',repo+'recurrent/fit.py')
end()

start('03   /   Evidence','What changes across the eight shots?')
para('Each test uses a new force direction, density and frequency. H1 and H2 preserve both speeds. H3 and H4 scale them together by 0.90 and 1.05. O1 moves the source horizontally. O2 changes both horizontal position and depth. R1 and R2 vary one speed independently.','lead')
table([47,84,62,67,66,66,64,64],['Shot','Vp / Vs','Hz','3D','Late','Line','Div.','Curl'],
      [[k,f"{v['input']['vp_vs_rho'][0]:.0f} / {v['input']['vp_vs_rho'][1]:.0f}",f"{v['input']['hz']:.2f}",
        *[pct(study['shots'][k]['jepa'][m],2) for m in ('volume','late','line','p_error','s_error')]]
        for k,v in ref['runs'].items() if k in study['shots']],h=21)
para('Speeds are in m/s. Divergence and curl measure compressional and shear deformation on 2,700 interior sites. These derivative errors supplement the full displacement errors. All remain uncorrected for time or amplitude. The primary targets were at most 3% on the volume, 5% after 0.8 s and 3% on the receiver line.','note')
title('What the arrivals show')
para(f'The four primary shots have median divergence error of {pct(j["p_error"])} and curl error of {pct(j["s_error"])}. The best pooled lag was zero in both direct-arrival windows at 40 ms resolution. Smaller phase shifts may be present. The ratio tests expose the missing independent P-speed input. Their median divergence error rose to {pct(stat("ratio","jepa")["p_error"],1)}.')
title('How the test was controlled')
para('Six training shots supplied the basis. Two validation shots favored 30 dimensions and 1,800 optimization updates over 24 dimensions and 600 updates. This compares configurations, so the two changes cannot be separated. We froze the models before scoring the eight tests. The evaluation retained every shot and used the final iterate of each run.')
para('The four primary observations share one source location and a family of scaled material properties. The shots provide evidence of interpolation for a restricted experiment. They cannot establish generalization to arbitrary sources, new rock structures, anisotropy or field data.','risk')
link('Shot definitions and numerical setup',repo+'recurrent/REFERENCE.md')
link('Evaluation criteria',repo+'recurrent/PROTOCOL.md')
end()

start('04   /   Resolution','What the decoder can represent')
para('These vertical sections show signed vertical displacement on the nearest sampled y plane at +0.80 s, with x increasing to the right and depth down. The residual is the forecast minus the FD reference. We use the first seed throughout.','lead')
with np.load(OUT/'observations.npz') as z:
    for key,cap,gain in [('H1','H1    Original source site',500),('O2','O2    Source moved 192 m in -x, 224 m in +y and 160 m up',1)]:
        title(cap)
        a=z[key+'_slice']
        b=z[key+'_jepa30_17_slice']
        image_row([a,b,b-a],['Finite differences','Recurrent JEPA',f'Residual  × {gain}'],np.quantile(abs(a),.99),99,(1,1,gain))
para('Both rows span x = 0 to 3,008 m and depths of 64 to 2,496 m. Red and blue mark opposite signs. Each row clips at the 99th percentile of absolute FD amplitude. Only the H1 residual is magnified.','note')
title('Could a better recurrent state alone fix the errors?')
table([188,110,108,114],['Source change','Measured error','Best possible','Outside basis'],
    [[label,pct(r['volume'],2),pct(r['oracle'],2),pct(r['fraction_outside'],1)] for k,label in [
     ('O1','Horizontal shift'),('O2','Lateral and depth shift'),('R1','P speed only'),('R2','S speed only')]
     for r in [diag['spatial'][k]]],h=20)
para('We gave each frame the best 30 coefficients by least squares against the known answer. The final column reports the fraction of measured squared error left after this fit. The calculation holds the spatial decoder fixed and discards all temporal constraints. It is an offline lower bound for that decoder.','note')
para('<b>Interpretation.</b> Shifting the learned patterns also shifts surface effects. Changing the common time scale cannot move P and S arrivals independently. A useful next model needs a spatial representation that adapts to source position and separate wave speeds.','risk')
end()
start('05   /   Checks','Speed, continuation and numerical error')
title('How much time does a forecast take?')
table([68,95,119,114,124],['Shot','FD (s)','JEPA (ms)','Direct (ms)','DMD (ms)'],
      [[k,f"{r['fd']:.3f}",*[f'{1000*np.median(r[a+"30_17"]):.2f}' for a in arms]] for k,r in timing['samples'].items()])
para(f'The median of four paired speed ratios was {bench["jepa30_17"]["paired_speed"]:.0f}×. The reduced models reuse three spatial bases totaling about 58 MB on disk. Reading and expanding them took a median {1000*np.median(timing["load_weights"]):.1f} ms with a warm file cache. Training and six offline reference shots are additional costs. A reusable linear response at fixed geometry makes this a particularly favorable case for any reduced method.')
para('One Apple silicon CPU host. Each reduced timing uses 12 warm calls per shot, seed 17. The homogeneous C++ FD code ran once per shot with parallel spatial slices, including setup and 1,120 steps. Output buffers were allocated before its clock. Timings include output sampling and exclude export. The two FD implementations agreed to within 0.001% on every timed volume and line.','note')
title('Can the learned dynamics continue?')
ex=diag['extension']
table([163,119,119,119],['Extra 1.2 seconds','3D error','Line error','Best 3D fit'],
    [[label,*[pct(avg(ex,a,k),2) for k in ('volume','line','oracle')]] for a,label in arms.items()],high=(1,))
para('Continuing H1 from rest to +3.2 s gave a bitwise match between the two FD runs through +2.0 s. The table scores the added samples only. Their FD volume norm was 12% of the earlier norm. The JEPA state stayed bounded for 1,000 steps. Its transition matrices have spectral radii of 0.986–0.988. Accuracy on the weak tail remains poor.')
title('Numerical sensitivity on H1')
h=ref['H1']
if 'refined' in h:
    sense=load('sensitivity')
    table([244,94,88,94],['Compared with the finer run','FD volume','FD line','JEPA 3D'],
        [[label,pct(h[k]['vol']['error'],4),pct(h[k]['line']['error'],4),pct(avg(sense[k],'jepa','volume'),4)] for k,label in [
            ('halfdt','32 m grid, time step halved to 1.25 ms'),('refined','16 m grid, 1.25 ms time step')]],h=20)
para('The baseline uses a 32 m mesh, 2.5 ms steps, a free surface and outgoing sides and base. Refinement preserves physical output locations and the 72 m Gaussian source width. These are sensitivity checks on one shot. No continuum accuracy or convergence order is established.','note')
if 'refined' in h:
    para('On this shot, the baseline FD and the learned model have nearly equal error against the 16 m solution. No finer solution was used for fitting or model selection.','key',gap=5)
link('Reproduce the experiment',repo+'recurrent/README.md')
end()
C.save()
