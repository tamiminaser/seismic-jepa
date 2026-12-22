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
C = Canvas(str(HERE/'Moving-Sources.pdf'), pagesize=(612,792), invariant=1)
C.setTitle('JEPA for seismic forward modeling | Moving sources in homogeneous 3D solids')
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
    text(L,768,'22 DEC 2026      /      SEISMIC JEPA     •     MILESTONE 1B',8.5,gray,True)
    text(R,768,f'{C.getPageNumber():02d}     /     04',9,teal,True,'r')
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
old=load('legacy')['base']
diag=load('projection')
times=load('timing')
bench=times['summary']
ref=load('refined')
base=study['base']
arms={'jepa':'Recurrent JEPA','direct':'Direct training','dmd':'DMD with control'}
keys=list(old['shots'])
def pct(x,n=2):return f'{100*x:.{n}f}%'
def d(k,window,m):return np.mean([v[m] for v in diag[k][window].values()])
def errors(row):return [pct(row[i],3) for i in ('volume','late','line')]
def paired(arm):return pct(-study['paired'][arm]['median'])
def med(m):return base['jepa']['median'][m]
def tm(a,m='seconds'):return bench[a]['median'][m]
def floor(k):return d(k,'base','floor30')
def measure(k):return base['jepa']['shots'][k]
def cont(k):return study['tail']['jepa']['shots'][k]
j=base['jepa']['median']
start('01   /   Findings','Can a recurrent JEPA follow a new source?')
para('We moved the source and changed the P-to-S speed ratio in a homogeneous 3D solid. A new source-conditioned model matched the finite-difference waveforms within the target errors for all six shots through two seconds after the pulse peak.','lead')
para(f'<b>The improvement is shared.</b> Median three-component error fell from {pct(old["median"]["volume"])} with the previous model to {pct(j["volume"])}. Direct training and dynamic mode decomposition with control (DMDc) both produced slightly smaller errors on every shot.','key')
title('Six new shots against the 32 m finite-difference reference')
table([155,83,77,72,67,66],['Method','3D error','Late 3D','Line','Time (s)','Pass'],
      [[label,*errors(base[a]['median']),f'{tm(a):.3f}',f'{sum(base[a]["passes"].values())} / 6'] for a,label in arms.items()]+
      [['Earlier JEPA model',*errors(old['median']),'n/a','0 / 6'],
       ['Homogeneous FD','Reference','Ref.','Ref.',f'{bench["fd_seconds"]:.3f}','-']],high=[1],h=21)
para('Errors are medians of per-shot relative L2 errors in signed displacement. The late interval is (0.80, 2.00] s. The line measures vertical displacement at 96 receivers. A pass requires at most 3% volume, 5% late volume and 3% line error on the same shot. Times include new source conditioning.','note')
title('What changed since the first benchmark')
para('The previous model shifted a fixed spatial basis when the force moved. That also shifted the response of the stationary boundaries. We now use 52 offline force simulations to construct a different spatial decoder for each source, force direction and velocity ratio. All three methods share this decoder. A 30-number recurrent state advances from rest without a numerical wave solver or calibration on the new shot.')
para(f'The median paired warm speedup over one CPU implementation of finite differences was <b>{tm("jepa","speedup"):.2f} times</b>. The gain belongs to the full reduced model. JEPA increased the median paired error by {paired("direct")} relative to direct training and {paired("dmd")} relative to DMDc. Neither comparison met the 5% improvement criterion.')
title('Where the conclusion ends')
para(f'The six cases test interpolation within a restricted family of isotropic media. Beyond the nominal training horizon of +2.40 s, the two extended records had {pct(study["tail"]["jepa"]["median"]["volume"])} median 3D error. We have no evidence here for dependable long forecasts, heterogeneous geology or anisotropy.','risk')
link('Experiment code, weights and reproduction instructions',repo+'mobile/README.md')
end()

start('02   /   Validation','What the six shots actually test')
para('Five shots move the force horizontally. Four change its depth. M3 retains the original nominal site and changes the P speed. All six have locations and velocity ratios absent from the augmented training bank. The closest training sites are 32 to 120 m away.','lead')
table([48,98,67,69,62,61,61,54],['Shot','Offset (cells)','Vp / Vs','Previous','JEPA','Late','Line','Best*'],
      [[k,ofs,f'{vp/vs:.3f}',pct(old['shots'][k]['volume']),*[pct(measure(k)[v]) for v in ('volume','late','line')],pct(floor(k))]
        for k,ofs,vp,vs in zip(keys,['-5, +7, 0','+7, -6, +5','0, 0, 0','-7, -3, -4','+4, +5, +3','+6, -7, -5'],
                                [3000,3000,3100,2860,3240,3190],[1700,1700,1700,1650,1740,1770])],left=2,h=20)
para('Offsets are in 32 m cells along x, y and depth from (1536, 1536, 960) m. Previous and JEPA are full-volume errors. *Best is a retrospective lower bound for the JEPA decoder using the reference at every frame. See page 4.','note')
title('M6 at +0.80 s, vertical displacement')
with np.load(OUT/'observations.npz') as z:
    a=z['M6_slice']
    b=z['M6_jepa_17_slice']
    image_row([a,b,b-a],['FD reference','JEPA, seed 17','Residual x 20'],np.max(abs(a))*.62,130,(1,1,20))
para('The x-z section at y = 1536 m spans x = 0 to 3008 m and depth = 64 to 2496 m, increasing downward. Orange is positive and blue negative. The common display clips at 62% of the reference peak. The residual is prediction minus reference and is magnified for visibility.','note')
title('Wave modes and numerical sensitivity')
para(f'The median errors in direct arrival windows were {pct(med("p_direct_error"))} for divergence and {pct(med("s_direct_error"))} for curl. These are P and S proxies on an interior lattice. Peak correlations occurred at zero sampled lag on every shot. The 40 ms sampling interval limits the timing claim.')
para(f'After scoring we repeated M6, the largest JEPA error, at 16 m with a 1.25 ms step. Against this finer reference, the 32 m calculation differed by <b>{pct(ref["fd32"]["volume"])}</b> over the volume. JEPA differed by <b>{pct(ref["jepa"]["mean"]["volume"])}</b> over the volume, {pct(ref["jepa"]["mean"]["late"])} late and {pct(ref["jepa"]["mean"]["line"])} on the line. Two grids on one shot cannot establish continuum accuracy.','key')
end()

start('03   /   Methods','Where the spatial information lives')
para('A recurrent state carries the time evolution. A separate, source-dependent linear map converts that state into a vector displacement at each output point. The map accounts for most of the stored information and most of the runtime.','lead')
title('1    Learn a family of spatial responses offline')
para('Each of 52 simulations uses a different oblique force design, a 2.05 Hz Ricker pulse, shear speed 1700 m/s and density 2300 kg/m³. The P speeds are 2800, 3050 and 3300 m/s. Horizontal reflections and 90-degree rotations supply eight views of each source. They preserve the horizontal free surface and square domain. The padded sides and base use outgoing conditions.')
para('At each speed we fit radial and transverse displacement profiles by least squares. For the remaining volume response we store 20 temporal Fourier bins in separable spatial bases. For each bin, a kernel combines training examples according to source separation, force polarization and velocity ratio. Spherical Bessel functions impose an isotropic P/S correlation prior. The receiver line has its own compressed readout.')
title('2    Train three ways to advance the same state')
para('A proper orthogonal decomposition (POD) of spatial subsamples from the 28 central-speed runs gives 36 coordinates. Smoothing the training pulse supplies a second trajectory near 1.4 Hz. A regularized projection onto the readout retains 31 effective directions. All models advance a 30-dimensional state by a fitted linear transition plus a learned projection of four known pulse samples per 40 ms step.')
para('JEPA learns an orthonormal encoder by predicting a moving-average teacher’s future embeddings at 1, 4, 12 and 24 steps, with rollout and reconstruction losses. Direct training predicts the POD waveform with the same architecture and initialization. DMDc fixes the leading POD directions. Each uses a ridge fit for the transition. The two learned objectives use seeds 17, 43 and 83, with 1800 updates each. DMDc is deterministic.')
title('3    Forecast a new shot without a reference prefix')
para('With c = Vs / 1700, evaluate the recurrence at frequency f / c and time c t, then scale amplitude by 2300 / (density × c²). The decoder uses the query force, location and Vp / c. The scaled readout interpolates nearby states on both sides, so it requires a known pulse and offline output. The state transition itself is causal.')
para('The recurrence has no local wavefield exchange. The model interpolates a compressed library of simulated responses. A new shot needs neither an FD solve nor fitting, but the method relies on strong isotropic structure and a fixed output geometry.','risk')
link('Frozen protocol and design choices',repo+'mobile/PROTOCOL.md')
end()

start('04   /   Interpretation','The limit of a fixed spatial readout')
para('How much could a perfect time predictor recover? We let each frame choose the best possible coefficients using its FD solution. These fits are diagnostics and never enter the forecasts.','lead')
outside=np.median([d(k,'base','outside') for k in keys])
para(f'The median 3D error floor was <b>{pct(np.median([floor(k) for k in keys]))}</b>, close to the measured {pct(med("volume"))}. A median <b>{pct(outside,1)}</b> of squared forecast error lay outside the range of the fitted decoder. This leaves little room for a different recurrence alone.','key')
title('When the record extends beyond training')
table([81,103,117,112,107],['Shot','2.00 to 3.20 s','2.40 to 3.20 s','Best possible*','Predicted norm*'],
      [[k,pct(study['extension']['jepa']['shots'][k]['volume']),pct(cont(k)['volume']),
        pct(d(k,'tail','floor30')),pct(d(k,'tail','relative_norm'))] for k in ['M1','M6']],h=21)
para('The first two numeric columns give relative 3D error. *The final columns cover (2.40, 3.20] s. Predicted norm divides the forecast L2 norm by the FD norm. Both shots show substantial signal loss. The training response taper begins after +2.16 s on the canonical clock.','note')
para('The two extended FD records contain weaker late motion. Their final 0.8 s norms are 6.21% and 5.49% of the corresponding primary norms. A zero forecast has 100% relative error. The stable learned states decay, but fail to recover the remaining waveform.')
title('Where the runtime goes')
table([166,86,85,95,88],['Warm CPU time','Kernel','Build map','State + output','Total'],
      [[label,*[f'{1000*tm(a,k):.1f} ms' for k in ['condition','readout','forecast','seconds']]] for a,label in arms.items()],high=[1])
para(f'Apple silicon, one host. Three warm forecasts per shot and method, seed 17, with fresh maps. Two homogeneous FD timings per shot. Medians are calculated within shots and then across shots. Component medians need not sum to totals. One-time library setup took {times["setup_seconds"]:.2f} s. File output and model training are excluded.','note')
para(f'The 52 training runs took {bench["bank_seconds"]:.0f} s including file writes. At the observed median savings, this cost alone corresponds to about {bench["bank_seconds"]/(bench["fd_seconds"]-tm("jepa")):.0f} new shots. Compression, training and development add further cost. No GPU comparison was performed.')
title('A criterion for the next experiment')
para('Test whether spatial exchange among local latent states lowers the error beyond +2.40 s. Match the decoder, training data and compute across JEPA and direct learning. Require reliable continuation before extending the experiment to layered geology.','key')
link('Raw timing records, scores and projection evidence', 'https://github.com/tamiminaser/seismic-jepa/tree/main/mobile/results')
end()
C.save()
