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
S=load('replication')
agg=S['combined']['medians']
rows=S['rows']
contrasts=S['combined']['contrasts']
pilot=load('summary')
audit=load('audit')
timing=load('timing')['medians']
pct=lambda x,n=2:f'{100*x:.{n}f}%'
def err(m,col='volume',suite='combined'):
    return pct(S[suite]['medians'][m][col])
arms={'wave':'Waveform only','direct':'Direct waveform target','pod':'POD target','random':'Random linear target',
      'fixed':'Frozen nonlinear target','jepa':'JEPA','field':'Reduced elastic solver'}
navy, ink, gray = '#113547', '#1B3947', '#45606E'
teal, blue, red = '#006D63', '#285A90', '#AE4527'
mist, line, mint, cream = '#F0F5F7', '#C2D3D8', '#E5F4EF', '#FCF1E9'
repo = 'https://github.com/tamiminaser/seismic-jepa/blob/main/'
C = Canvas(str(HERE/'Solver-Free-JEPA.pdf'), pagesize=(612,792), invariant=1)
C.setTitle('JEPA for seismic forward modeling | A solver-free test in 3D elastic media')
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
    text(L,768,'21 DEC 2026      /      SEISMIC JEPA     •     SOLVER-FREE STUDY',8.5,gray,True)
    text(R,768,f'{C.getPageNumber():02d}     /     07',9,teal,True,'r')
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

start('01   /   Findings','Solver-free JEPA for 3D elastic waves')
para('Can learning to predict wavefield features improve seismic forward modeling in unfamiliar rock? We trained a neural operator to predict motion from geology and a source, then changed what it learned to predict during training.','lead')
para(f'<b>Finding.</b> Across 16 held-out shots, the JEPA model reached {err("jepa")} median three-component displacement error. Its paired change against the direct target was {contrasts["direct"]["median"]:+.2f}%, where positive favors JEPA. The project required at least 5%.','key')
title('One forecast architecture, six training objectives')
table([177,76,76,93,98],['Method','Pilot F','Repeat G','All 16','Late, all 16'],
    [[label,err(m,suite='F'),err(m,suite='G'),err(m),err(m,'late')] for m,label in arms.items()], high=(6,),h=21)
para('Lower is better. Each column takes the median across shots after averaging seed-specific errors for each shot. The reduced solver is a separate benchmark. It provides no input to the learned forecasts. The frozen nonlinear control was added after the pilot.','note')
title('What changed relative to the earlier experiments')
para('The previous propagation circuit advanced mass-scaled displacement and auxiliary channels with stiffness-derived rotations. Here, neural networks learn the delays, coupling and amplitudes of six wave packets. A learned spatial graph carries the source to 3D cells. Neither a spatial wave equation nor a stored reference response is evaluated during deployment.')
para('The model predicts a fixed recording interval. Its frequency coordinates can be read by a bank of oscillators. It has no calibrated continuation beyond the record. The test establishes whether a solver-free forward map can transfer, while a causal, indefinitely recurrent propagator remains a separate goal.')
para(f'<b>Practical boundary.</b> The JEPA forecast took {timing["jepa"]:.2f} s on the timed pilot shots. At {err("field")} error, the numerical comparator remains the more accurate option. Every neural variant runs the same inference operations.','risk')
link('Open the experiment and reproduce the results',repo+'free/README.md')
end()

start('02   /   Model','How a source becomes a wavefield')
para('Inputs include the 3D distribution of ten solid rock classes, their elastic properties, the location and peak frequency of a Ricker source, and a vector force or symmetric moment tensor. The input contains no measured motion.','lead')
para('References use a 32 m mesh, 2.5 ms time steps, a free top and outgoing sides and base. Volume error is the relative L2 norm over 70 × 39 × 48 × 48 three-component vectors. The late interval is (0.8, 2.0] s. The line samples vertical motion at 96 receivers every 20 ms.','note')
title('A learned graph for the entire recording interval')
for j,(label,desc) in enumerate([
    ('1   Encode the medium','Density, P and S speeds, three VTI parameters and location'),
    ('2   Send source messages','Four direct and two surface-path lengths with learned delays'),
    ('3   Mix spatial features','Exchange signed signals inside groups of eight adjacent sites'),
    ('4   Read the record','Synthesize three displacement components or a receiver gather')]):
    rect(L,y,W,31,[mist,mint][j%2])
    text(L+9,y+19,label,10.1,navy,True)
    text(L+172,y+19,desc,10,ink)
    y+=33
y+=8
para('For each source-to-site link, the graph samples 16 locations along the segment, six offsets near its midpoint, both endpoints and four pooled depth intervals. A shared network encodes the depth intervals. A second network mixes their contributions with direction, depth, distance and source frequency. Links within each 2 × 2 × 2 output cell exchange their deviations from the cell mean.')
para('Each of six channels predicts a delay equal to its path length in kilometers times a learned factor between 0.13 and 0.93 s/km. Two lengths use the surface image of the source. A mirrored path supplies a geometric feature only. The graph learns the amplitudes and phases. It imposes no reflection coefficient, stiffness update, traveltime equation or numerical boundary closure.')
title('A signed, source-linear latent state')
para('The force and tensor are rotated into a local basis. Each channel maps them linearly into three complex amplitudes. A phase shift moves the packet in time. The global Cartesian amplitudes exchange a second message within the cell and receive a Ricker spectral envelope. A geometric scaling of 0.15 / (distance in km + 0.12) restores the output scale.')
para('There are 24 frequencies from 1/6 to 4 Hz, with two real coefficients per component and frequency. Reading all times together is equivalent to rotating each sine-cosine pair by its frequency times the sample interval. The maximum measured relative superposition residual across the 15 original runs was 1.42 × 10<super>-7</super>.','key')
para('The graph is nonlocal through its source links, with limited lateral exchange. It uses a prescribed source wavelet and a fixed frequency basis. Nothing forces exactly zero precursors, correct multiples, traction cancellation or perfect absorption.','note')
end()

start('03   /   Attribution','What makes this a JEPA experiment?')
para('A Joint Embedding Predictive Architecture predicts a representation of a withheld observation. Here a context encoder sees the graph’s predicted spectral state. A slowly updated target encoder sees the corresponding reference trace during training.','lead')
title('Shared training problem')
para('Thirty-one training shots supplied 2,304 sampled cells each. Four validation shots supplied 768 cells each. A cell carries eight sites with three displacement records of 70 samples. Adjacent sites share context, so the independent examples for transfer are geological models, not individual waveform samples.')
para('Every run minimizes signed waveform mean squared error in range-scaled coordinates, divided by a training-shot RMS factor before squaring. The reference-derived normalization enters training losses only. The auxiliary loss passes gradients through the online encoder, the predicted spectral amplitudes and the entire graph. There is no observed wavefield history or per-shot optimization at deployment.')
title('What each auxiliary predictor targets')
table([150,370],['Arm','Withheld target during training'],[
    ['Direct','All 70 signed waveform samples, with a global batch RMS scale'],
    ['POD','16 principal directions estimated on training waveforms'],
    ['Random','16 random orthonormal directions'],
    ['Frozen nonlinear','Initial nonlinear encoder held fixed throughout training'],
    ['JEPA','Moving-average encoder of the withheld waveform']],left=2,high=(5,),h=21)
para('The online encoder maps 48 spectral coordinates through 48 hidden units to 16 features. The target branch uses a truncated Fourier analysis of the withheld record. JEPA updates its teacher with 2.5% of the current online weights after each step. The target has no gradient. A covariance penalty discourages collapse. All 16-feature targets are standardized by coordinate within the batch.')
para('The direct head uses 11 hidden units and the other heads use 29, giving 957 parameters per head. With the online encoder each auxiliary arm adds 4,093 trainable parameters. The waveform-only model omits the auxiliary loss. The 36,090-parameter deployment model is identical in size in every comparison.')
para('<b>Pairing.</b> Three seeds per arm share initial graph weights, batches and 4,000 AdamW updates. Each model selects the lowest mean validation error from 16 checkpoints. The control with a fixed nonlinear target changes only the teacher update. It was specified after F and before G.','key')
link('Read the original decision rule',repo+'free/PROTOCOL.md')
link('Read the independent replication plan',repo+'free/REPLICATION_PLAN.md')
end()
start('04   /   Transfer','Do the gains repeat in new geology?')
para('Each family has an oblique force and a double couple on separate realizations. Location, mechanism, peak frequency and Earth properties vary together. The peaks are new, but their spectra overlap training. These are synthetic VTI media with a shared rock vocabulary.','lead')
title('Relative reduction in volume error against direct prediction')
families=['Interfering folds','Buried valleys','Bedded evaporites','Collapse pipes','Stacked fans','Boudinage','Slump blocks','Volcanic tablemounts']
vals=np.array(contrasts['direct']['shots']).reshape(8,2)
mx=max(1.5,np.ceil(abs(vals).max()*2)/2)
for x,t in [(L,'Geological family'),(L+370,'Force'),(L+438,'Double couple')]:text(x,y+10,t,9,gray,True)
rect(L+358,y+4,7,7,teal)
rect(L+426,y+4,7,7,blue)
y+=17
for j,(label,vs) in enumerate(zip(families,vals)):
    if j%2==0:rect(L,y,W,22,mist)
    text(L+5,y+14,('F' if j<4 else 'G')+str(1+2*(j%4))+'–'+str(2+2*(j%4))+'   '+label,9.6,ink)
    pos=L+263
    rect(pos,y,1,22,gray)
    for i,(v,c) in enumerate(zip(vs,[teal,blue])):
        width=103*v/mx
        rect(pos+min(width,0),y+4+i*8,max(abs(width),.35),6,c)
        text([L+398,R-4][i],y+14,f'{v:+.2f}%',9.3,c,True,'r')
    y+=22
for dx,v in [(-103,-mx),(0,0),(103,mx)]:text(pos+dx,y+10,f'{v:g}%',8.5,gray,False,'m')
y+=22
para('Positive values favor JEPA. Each bar averages 100 × (1 − JEPA error / control error) over three paired seeds for one shot. The combined statistic takes the median across all shots. Comparing the two separate group medians gives a different quantity.','note')
title('Matched comparisons across both tests')
table([163,72,72,84,62,67],['Comparator','F gain','G gain','Pooled','Wins','Flip p'],
      [[arms[m],*[f'{S[k]["contrasts"][m]["median"]:+.3f}%' for k in ['F','G','combined']],
        str(d['wins'])+'/16',f'{d["sign_flip_p"]:.3f}'] for m,d in contrasts.items()],high=(2,),h=18)
para('The last column uses the mean of eight family means under all 256 possible sign flips, two-sided. It assumes independent, symmetric null differences. The tests are exploratory and unadjusted for multiple comparisons. The 16 shots share a generator style and do not establish population-level generalization.','note')
para('Against direct prediction, the descriptive 95% family bootstrap interval was -0.063% to +0.566% on F and +0.059% to +0.812% on G (256 ordered resamples each). Seed-level gains across both tests were +0.54%, -0.22% and +0.40%.','note')
para('<b>No reliable advantage.</b> The smallest unadjusted p was 0.0469, or 0.2344 after Holm adjustment across five comparisons. Most paired gains favor JEPA over POD. The separate error medians favor POD. Taking the median of paired ratios answers a different question from comparing two marginal medians.','risk')
end()

start('05   /   Wavefields','What the model preserves and misses')
para('Vertical displacement from the first force and first double couple in the pilot. All panels use the first paired seed. Red and blue represent opposite signs. Each row shares the reference scale, clipped at its 99th percentile of absolute amplitude.','lead')
with np.load(OUT/'observations.npz') as file:
    for key,label in [('F1','F1    Oblique force in interfering folds'),('F2','F2    Double couple in interfering folds')]:
        title(label)
        a,b=file[key+'_slice'],file[key+'_jepa17_slice']
        image_row([a,b,b-a],['Reference','JEPA','Forecast minus reference'],np.quantile(abs(a),.99),108)
    para('Vertical x–depth sections at 0.80 s on the closest sampled y plane to the source. Horizontal distance runs from 0 to 3.008 km. Depth increases downward from 64 to 2,496 m.','note')
    title('F2    Vertical receiver gather at 160 m depth')
    a,b=file['F2_ref'],file['F2_jepa17_line']
    image_row([a,b,b-a],['Reference','JEPA','Forecast minus reference'],np.quantile(abs(a),.99),95)
para('Receiver x increases from 0 to 3.04 km along y = 1.536 km. Time increases downward from −0.78 to 2.00 s. The source peak is at zero. Neither amplitude nor lag has been adjusted.','note')
para(f'The pilot median line error was {err("jepa","line","F")} with JEPA and {err("direct","line","F")} with the direct target. The median energy-weighted RMS phase error for JEPA was {pilot["medians"]["jepa"]["phase_deg"]:.1f} degrees in the 0.5–5 Hz band.','key')
end()

start('06   /   Diagnostics','Where does the error come from?')
para('The model correctly reacts to some changes in geology. An intervention below the direct paths reveals why this is insufficient for imaging weak reflectors.','lead')
title('Changing the Earth and removing spatial exchange')
para('For seed 17, changing the rock map and elastic table while keeping the source fixed raised median JEPA volume error on F from 56.61% to 70.89%. Removing both within-cell exchanges raised it to 57.21%. These interventions use the fitted network without retraining. They measure dependence at inference.')
title('A buried lens changes the receiver response')
table([130,124,133,133],['Historical case','Waveform only','Direct target','JEPA'],
      [[k,*[pct(np.mean([b["error"] for a,b in row.items() if a.startswith(m)])) for m in ('wave','direct','jepa')]]
       for k,row in audit['buried'].items()],h=19)
para('Relative error of the change in the gather after inserting a salt lens, averaged over seeds. The unmodified X cases contributed training data. This retrospective intervention is a diagnostic. Predicting zero change scores 100%. Every method above failed to improve on that baseline in these averages.','note')
title('Could the predicted packet delays support better traces?')
span=load('span')
table([165,82,93,88,92],['Model','Actual','Fit packets','Cut 1%','Spectrum'],
      [[arms[m],*[pct(np.median(row[c])) for c in ['error','free_amplitudes','retained100','free_spectrum']]] for m,row in span.items()],high=(1,),h=19)
para('This post hoc bound uses 512 sampled cells per F shot and seed 17. At each site and component, keep the incoming neighbor signal and predicted delays fixed. Fit the residual to 12 sine and cosine packet responses with independent coefficients. Discard singular values below 0.001% of the largest, or 1% for the stricter check. The last column allows all 48 spectral coefficients to vary freely.')
para('<b>Interpretation.</b> The reference reveals that much of the error could be corrected by changing packet coefficients. Large or compensating amplitudes can also mimic small timing shifts. These fits require the answer and relax the shared loading rules. They measure representational capacity only.','risk')
para('The model also leaks signal into early times. Through −0.40 s the pilot JEPA norm was 1.59% of the full reference norm, versus 0.28% for the reference itself. The finite-window basis imposes no exact onset.','note')
end()

start('07   /   Implications','What a useful JEPA advantage would require')
title('The target embeddings contain signal')
para('The JEPA target codes used 14.05–14.65 effective dimensions out of 16 on validation, measured by squared covariance trace divided by the trace of its square. Prediction relative mean squared error was 0.227–0.242. Shifting targets between cells within each shot raised error to 1.70–1.73. This rules out constant target codes in the measured sample.')
title('A separate compression test')
probe=load('probe')
table([260,260],['Frozen 16-coordinate representation','Median sampled volume error'],
      [[arms.get(m,{'pca':'Principal components of forecast','synthesis':'Original synthesis (48 coordinates)'}.get(m)),pct(v)] for m,v in probe['medians'].items()],h=18)
para('A common waveform-only graph supplied each encoder with the same input per seed. A new affine ridge readout learned from 32 labeled cells per training shot. Evaluation used 512 cells per pilot shot. POD here identifies the encoder trained against a fixed POD target. The principal-component row directly compresses the common input. This test was planned after validation and is secondary.','note')
title('Wall time is a separate claim')
table([174,88,88,83,87],['Method','Seconds','3C error','Late 3C','Line'],[[arms[m],f'{t:.3f}',err(m,suite='F'),err(m,'late','F'),err(m,'line','F')] for m,t in timing.items()],high=(3,),h=19)
para('The four timing shots were F1, F4, F5 and F8. After warmup, each method ran twice per case in reverse orders on one Apple silicon Mac. The table summarizes the median of per-shot means. Errors cover all eight F shots. PyTorch used one thread and seed 17. The parallel native solver used its internal clock. Both include material setup and all output sampling in memory. Neither includes training or file export.','note')
para('<b>Next experiment.</b> Train a second network to predict the change caused by a buried structure from paired geological models. Give all arms identical difference supervision. Require correct scattered polarity, timing and amplitude in new structures before claiming a practical advantage.','key')
link('Experiment design, source code, measurements and replication',repo+'free/README.md')
link('Background and related work in JEPA and seismic modeling',repo+'review/JEPA-Seismic-Review.pdf')
end()
C.save()
