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
C = Canvas(str(HERE/'Long-Horizon.pdf'), pagesize=(612,792), invariant=1)
C.setTitle('JEPA for seismic forward modeling | Long-horizon recurrent prediction')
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
    text(L,768,'22 DEC 2026      /      SEISMIC JEPA     •     MILESTONE 1D',8.5,gray,True)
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

d=load('scores')
prior=load('old')
timing=load('timing')
clock=timing['summary']
growth=load('growth')['summary']
reset=load('reset')
shots=list(d['tail']['jepa']['shots'])
models={'jepa':'JEPA with memory','direct':'Direct prediction','fixed':'Fixed POD messages',
        'state':'No new embedding','frozen':'Frozen target','short':'Short history',
        'noenergy':'No energy penalty','plain':'State loss only','onestep':'Single-step fit'}
def pc(val,n=2):
    return f'{val*100:.{n}f}%'
def gp(val,n=2):
    return f'{val*100:+.{n}f}%'
def med(w='tail',a='jepa',m='volume'):
    return (prior[w]['jepa'] if a=='previous' else d[w][a])['median'][m]
def pair(a,b='jepa',m='volume'):
    return d['comparisons']['tail'][b+'_'+a][m]
def score(w,k,m='volume',a='jepa'):
    return (prior[w]['jepa'] if a=='previous' else d[w][a])['shots'][k][m]
def count(w):
    return sum(d[w]['jepa']['passes'].values())
with np.load(OUT/'observations.npz') as data:
    e=np.stack([data[k+'_jepa_17_vol'][0] for k in shots])
    share=np.median(e[:,80:].sum(axis=1)/e.sum(axis=1))
    hardest=max(shots,key=lambda k:score('tail',k))
    v=data[hardest+'_section']
    u=data[hardest+'_jepa_17_section']
    ref=data[hardest+'_reference'][160:]
    pred=data[hardest+'_jepa_17_gather'][160:]

start('01    /    Findings','Can JEPA sustain late elastic arrivals?')
para(f'On eight new 3D shots, the revised recurrent model lowered median error over the last 0.8 s from <b>{pc(med(a="previous"))} to {pc(med())}</b>. Direct prediction achieved {pc(med(a="direct"))}. The improvements transfer across training objectives.','lead')
title('The answer depends on the time window')
para('Each simulation begins at rest 0.80 s before a Ricker pulse peaks. We forecast three displacement components at 89,856 locations and the vertical motion of 96 receivers. We compare against a new staggered-grid elastic finite-difference (FD) simulation for each shot, using signed samples without a time shift or amplitude fit.')
table([174,88,86,84,88],['Physical interval','1C volume','1D volume','1C line','1D line'],
      [[name,pc(med(w,'previous')),pc(med(w)),pc(med(w,'previous','line')),pc(med(w,'jepa','line'))]
       for name,w in [('Through +2.00 s','base'),('Through +3.20 s','full'),('(+2.00, +3.20] s','extension'),('(+2.40, +3.20] s','tail'),('(+2.60, +3.20] s','after26')]],high=[4],h=21)
para('Both columns for 1C use the earlier model rerun on the same eight Q shots. Each cell is a median across shots after averaging relative L2 errors over three training seeds within each shot. The shaded row is the primary endpoint.','note')
para(f'The final 20 of 100 volumes contribute a median <b>{pc(share,3)}</b> of the reference sum of squared displacement over the entire record. The stronger early motion therefore dominates a whole-record score. All eight whole records have errors below 3% in both outputs. <b>{count("tail")} of eight</b> meet those bounds in the final interval.','risk')
title('Where the improvement came from')
para(f'Training through multiple updates reduced late volume error by a median paired {pc(pair("onestep","plain")["gain"])}. Longer history reduced it by {pc(pair("short")["gain"])} in a separate comparison. Both helped all eight shots. The full revision also changes fitting and stabilization, so those gains cannot be added together.')
para(f'The warm model took {clock["jepa"]["median"]["seconds"]:.3f} s versus {clock["fd_seconds"]:.2f} s for the CPU FD implementation. The median paired speed ratio of {clock["jepa"]["median"]["speedup"]:.2f}× applies at the errors above. This experiment demonstrates neither FD accuracy at late time nor a speed advantage attributable to learning target embeddings.','key')
link('Reproduce this experiment and inspect the wavefields',repo+'horizon/README.md')
end()

start('02    /    Method','From a known source to 512 local states')
para('A Joint Embedding Predictive Architecture (JEPA) trains one network to predict features that a second network extracts from a withheld observation. Here that observation is a future patch of three-component motion.','lead')
title('1    Start from the source')
para('The inputs are a location, force vector, Ricker peak frequency, density and two wave speeds. A shared model based on dynamic mode decomposition with control (DMDc) advances 30 coordinates. Its response maps are interpolated from compressed training simulations. A new shot requires neither a numerical solve nor a fit to measured traces.')
para('Canonical time equals physical time multiplied by the shear speed divided by 1700 m/s. At canonical +1.60 s we contract the global codes and response maps into the local basis. No reference history enters this transfer. Offline interpolation returns the requested physical times. The early response still depends on a training library.','note')
title('2    Continue in a local latent state')
para('An 8 × 8 × 8 graph partitions the output volume. Each block stores 224 proper orthogonal decomposition (POD) coefficients from four overlapping-in-time samples of a 5 × 6 × 6 region with three components. A step advances two samples, or 80 ms. The six face neighbors each send 112 features. The remaining 20 neighbors each send 24.')
para('We add leading coefficients from four earlier states. The 80, 160, 240 and 320 ms lags contribute 96, 96, 80 and 64 coordinates, respectively. Together the tokens cover 12 sample times. Six learned linear maps distinguish the top, interior and base, with separate weights near the sides. Effective P speed modulates local and face features. The model decodes the new frames for output only.')
title('3    Learn over uninterrupted trajectories')
para('The same 52 training shots supply every fit. After ridge initialization and four rounds of synthetic perturbations, we differentiate through 10 to 15 free updates to canonical +2.40 s. Training uses three passes, four shots per batch and the last iterate. The 1C directional encoders stay fixed.')
para('Alongside relative state error, the model matches regional sums of squared temporal increments. A 96-dimensional projection predicts features of future motion. The target follows 20% of each online update with gradients stopped. Orthogonal projection constrains the online directions. Both projection heads are discarded before prediction.')
para('The energy term measures motion within overlapping patches. It omits elastic strain, flux and cross-patch bookkeeping. An outgoing wave can leave the volume. Requiring conserved amplitude here would be physically misleading.','key')
end()

start('03    /    Controls','Which changes improve the forecast?')
para('We froze the model files and tests before scoring the new forecasts. All nine variants share the same early prediction, training shots, handoff time and output sampling. Each was fitted with seeds 17, 43 and 83.','lead')
table([152,76,73,72,74,73],['Model','Full 3D','Late 3D','Late line','Worst 4','Motion'],
      [[models[a],pc(med('full',a)),pc(med(a=a)),pc(med('tail',a,'line')),
        pc(med('tail',a,'worst4')),pc(med('tail',a,'kinetic_error'))] for a in models],high=[1],h=18)
para('Late denotes (+2.40, +3.20] s. Worst 4 takes the maximum across five disjoint 160 ms windows per fit. Motion is absolute relative error in the sum of squared 40 ms displacement increments within the tail. Lower is better.','note')
title('Paired reductions in late 3D error')
comparisons=[('Full revision vs 1C','jepa','previous'),('Multi-step vs single step','plain','onestep'),
             ('Long vs short history','jepa','short'),('Energy term vs none','jepa','noenergy'),
             ('JEPA vs no new embedding','jepa','state'),('JEPA vs frozen target','jepa','frozen'),
             ('JEPA vs direct','jepa','direct'),('JEPA vs fixed POD','jepa','fixed')]
pairs=[]
for label,a,b in comparisons:
    p=pair(b,a)
    pairs.append([label,gp(p['gain'],3),f"{p['wins']} / 8",' to '.join(gp(v,2) for v in p['ci'])])
table([199,83,65,173],['Comparison','Gain','Wins','95% bootstrap interval'],pairs,high=[2,3],h=17.4)
para('Gain is the median of one minus the first error divided by the second within each shot. Positive favors the first. Intervals use 20,000 shot resamples with all seeds kept together. These are descriptive intervals for eight designed shots.','note')
para('The decision rule required at least 5% gain and seven wins against direct, fixed POD, no new embedding and frozen target. JEPA cleared none of these four comparisons. The frozen target retained the benefit of an auxiliary projection. It outperformed the moving teacher by a small margin on every shot.','risk')
end()

start('04    /    Waveforms','Where does the late error appear?')
para('The eight sites are distinct from the training positions even after horizontal rotations and reflections. The force directions, speeds and frequencies vary jointly within a narrow family of homogeneous isotropic solids.','lead')
table([54,86,91,96,91,102],['Shot','Full 3D','1C late 3D','1D late 3D','Late line','Norm / FD'],
      [[k,pc(score('full',k)),pc(score('tail',k,a='previous')),pc(score('tail',k)),
        pc(score('tail',k,'line')),pc(score('tail',k,'norm'))] for k in shots],high=[shots.index(hardest)+1],h=17.7)
title(f'{hardest}   /   Vertical displacement at +2.80 s')
image_row([v,u,u-v],['FD reference','JEPA, seed 17','Residual, 2× display gain'],np.max(np.abs(v)),133,(1,1,2))
para('Depth increases downward from 64 to 2496 m. The section spans x = 0 to 3008 m at y = 1536 m.','note',4)
image_row([ref,pred,pred-ref],['Vertical receiver line','JEPA, seed 17','Residual, 2× display gain'],np.max(np.abs(ref)),69,(1,1,2))
para('The line spans x = 0 to 3040 m at 160 m depth. Time increases downward from +2.42 to +3.20 s. Each row uses the FD peak for its color limit. Red is positive, blue negative and white zero. Display gain can clip residuals.','note',6)
para(f'{hardest} has the largest late 3D error. Across shots the predicted displacement norm is {pc(med(m="norm"))} of FD, yet the error after normalizing each field to unit norm is {pc(med(m="shape"))}. A single amplitude correction cannot explain the discrepancy.','key')
end()

start('05    /    Limits','How fast do local errors accumulate?')
para('After scoring, we replaced the predicted history with exact FD samples for diagnostic runs only. We compared the same six two-frame targets on the canonical clock from just after +2.40 through +2.88 s.','lead')
title('Late 3D error at fixed leads from an exact history')
leads=['1','2','4','8','10','single']
table([133,60,60,60,60,60,87],['Fit','80 ms','160 ms','320 ms','640 ms','800 ms','One start'],
      [[models[a]]+[pc(reset[a]['median'][k]) for k in leads] for a in ('onestep','short','jepa')],high=[3],h=21)
para('Each fixed lead uses a fresh true history ending that far before each target block ends. One start uses true history once at +1.60 s and continues freely. Offline interpolation can use future samples. None of these resets is available in deployment.','note')
r=reset['jepa']['median']
para(f'Reconstructing the true blocks in the same POD basis gives {pc(r["pod"])} error. The learned transition produces {pc(r["1"])} at 80 ms and {pc(r["10"])} at 800 ms. A single true handoff still leaves {pc(r["single"])} error. Longer predictions compound errors even when the source initialization is exact.')
para(f'In a separate stress test with random histories, the largest JEPA state norm reached {growth["jepa"]["peak"]:.2f} times its initial value. By step 100 the largest ratio was {growth["jepa"]["100"]:.4f}. This finite probe tests transient growth at three material settings and three seeds. It cannot establish stability for arbitrary durations or inputs.','key')
title('Cost per complete shot')
fd=[row['fd'][0] for row in timing['runs'].values()]
rows=[]
for a in ('jepa','direct'):
    c=clock[a]['median']
    rows.append([models[a]]+[f'{c[k]:.3f} s' for k in ('initialize','forecast','seconds')]+[f'{c["speedup"]:.2f}×'])
table([137,104,94,87,98],['Warm model','Initialize','Continue','Total','FD / model'],rows,high=[1],h=20)
para(f'On one Apple silicon CPU host, each method ran three warm times per shot. The FD run used 1600 steps at 2.5 ms on the 32 m mesh. Its eight times ranged from {min(fd):.2f} to {max(fd):.2f} s. Times include sampled volume and line output in memory. Training, model loading and disk writes are excluded. Component medians need not sum to the total.','note')
para('The test covers force sources in uniform isotropic rocks and a single numerical reference resolution. The next experiment should compare propagation at several time scales on new shots, holding decoder, local history, training budget and direct supervision fixed. The most informative target is the rate at which waveform shape drifts with lead time.','risk')
link('Scoring protocol and matched controls',repo+'horizon/PROTOCOL.md')
link('Numerical reference and shot geometry',repo+'horizon/CASES.md')
end()
C.save()
