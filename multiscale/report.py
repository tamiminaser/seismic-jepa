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
C = Canvas(str(HERE/'Multiscale-JEPA.pdf'), pagesize=(612,792), invariant=1)
C.setTitle('JEPA for seismic forward modeling | Testing multiscale prediction in 3D')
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
    text(L,768,'22 DEC 2026      /      SEISMIC JEPA     •     MILESTONE 1E',8.5,gray,True)
    text(R,768,f'{C.getPageNumber():02d}     /     06',9,teal,True,'r')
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
prior=load('prior')
diag=load('diagnostic')
timing=load('timing')
clock=timing['summary']
g=load('growth')['summary']['jepa']
shots=list(d['tail']['jepa']['shots'])
models={'jepa':'Moving teacher','free':'No consistency','frozen':'Frozen teacher',
        'plain':'Unprojected motion','state':'State only','direct':'Direct prediction',
        'fixed':'Fixed POD messages'}
leads=['1','2','4','8']
def pc(val,n=2):
    return f'{val*100:.{n}f}%'
def gp(val,n=2):
    return f'{val*100:+.{n}f}%'
def record(w,a):
    return prior[w]['jepa'] if a=='previous' else d[w][a]
def med(w='tail',a='jepa',m='volume'):
    return record(w,a)['median'][m]
def pair(a,b='jepa',m='volume'):
    return d['comparisons']['tail'][b+'_'+a][m]
def score(w,k,m='volume',a='jepa'):
    return record(w,a)['shots'][k][m]
def count(w):
    return sum(d[w]['jepa']['passes'].values())
def diagnostic(label):
    return [diag['median'][h][label] for h in leads]
def row(label,values):
    return [label]+[pc(v) for v in values]
def curve(data,labels,colors):
    global y
    high=max(max(i) for i in data)
    inc=.01 if high<.10 else .025
    height=np.ceil(high/(inc*4))*inc*4
    left=87
    def point(i,v):
        return left+148*i,y+142-116*v/height
    for i in range(5):
        value=height*i/4
        _,t=point(0,value)
        text(78,t+3,pc(value,1),8.6,gray,False,'r')
        rect(left,t,444,.5,line)
    for i,t in enumerate(('80 ms','160 ms','320 ms','640 ms')):
        text(left+148*i,y+157,t,9,gray,False,'m')
    x=L
    for ds,label,color in zip(data,labels,colors):
        rect(x,y+5,12,3,color)
        text(x+16,y+10,label,9.4,color,True)
        x+=174
        pts=[point(i,v) for i,v in enumerate(ds)]
        C.setStrokeColor(HexColor(color))
        C.setFillColor(HexColor(color))
        C.setLineWidth(1.7)
        for (xx,yy),(a,b) in zip(pts[:-1],pts[1:]):
            C.line(xx,792-yy,a,792-b)
        for xx,yy in pts:
            C.circle(xx,792-yy,2.6,stroke=0,fill=1)
    y+=171

with np.load(OUT/'observations.npz') as data:
    e=np.stack([data[k+'_jepa_17_vol'][0] for k in shots])
    share=np.median(e[:,80:].sum(axis=1)/e.sum(axis=1))
    hardest=max(shots,key=lambda k:score('tail',k))
    v=data[hardest+'_section']
    u=data[hardest+'_jepa_17_section']
    ref=data[hardest+'_reference'][160:]
    pred=data[hardest+'_jepa_17_gather'][160:]
fitlogs=[load(f'jepa_{s}') for s in (17,43,83)]
shift=np.array([q['shift'] for q in fitlogs])
minimum=min(min(q['min_sv']) for q in fitlogs)
fd=[a['fd'][0] for a in timing['runs'].values()]
start('01    /    Findings','Does multi-timescale training reduce drift?',21.4)
para(f'On eight new 3D elastic shots, median late error decreased from <b>{pc(med(a="previous"))} to {pc(med())}</b> with the revised model. Additional training on state error alone reached {pc(med(a="state"))}. The experiment found no benefit specific to JEPA or to enforcing agreement between prediction paths.','lead')
title('The early wavefield dominates the whole-record score')
para('Each simulation starts at rest 0.80 s before an oblique force pulse peaks. We predict three signed displacement components at 89,856 sites and a vertical gather at 96 receivers through +3.20 s. The eight shots vary position, force direction, frequency, density and speed within homogeneous isotropic solids.')
table([174,88,86,84,88],['Physical interval','1D volume','1E volume','1D line','1E line'],
      [[name,pc(med(w,'previous')),pc(med(w)),pc(med(w,'previous','line')),pc(med(w,'jepa','line'))]
       for name,w in [('Through +2.00 s','base'),('Through +3.20 s','full'),('(+2.00, +3.20] s','extension'),('(+2.40, +3.20] s','tail'),('(+2.60, +3.20] s','after26')]],high=[4],h=21)
para('All cells use the same eight R shots, including the replay of 1D. Errors are L2 norms of the signed residual divided by the FD norm on the same interval, averaged over three training seeds within each shot and then summarized by the median across shots. No shifts or amplitude adjustments enter the scores.','note')
para(f'The final 20 volumes contain a median <b>{pc(share,3)}</b> of the full sum of squared displacement. All eight shots meet the 3% goal on both outputs over the full record. <b>None</b> meet it in the last 0.80 s, the primary interval beyond training.','risk')
para('The reference uses a 96 × 96 × 80 physical mesh with a free top and outgoing sides and base. The 32 m simulation advances 1600 steps of 2.5 ms. The 3D output interval is 40 ms and the line interval is 20 ms.','note')
title('What changed in this experiment?')
para('We trained the recurrent graph to agree with independently fitted predictions of the same future at 80, 160, 320 and 640 ms. The direct maps were fit on the same training trajectories as the graph. A source-deletion test and a projection bound on late motion reveal a limitation of those maps.')
para(f'The median warm CPU forecast took {clock["jepa"]["median"]["seconds"]:.3f} s against {clock["fd_seconds"]:.2f} s for the 32 m finite-difference reference. Direct supervision reached {pc(med(a="direct"))} late 3D error with the same deployment architecture. Both methods share the speed advantage over FD.','key')
link('Experiment, code and offline wavefield viewer',repo+'multiscale/README.md')
end()
start('02    /    Architecture','Two ways to predict the same future')
para('A joint embedding predictive architecture (JEPA) learns to predict features of a hidden observation. In this experiment the observation is an elastic wavefield at a later time. Only the teacher sees that future during training.','lead')
title('The deployed model takes one path')
para('Dynamic mode decomposition with control advances 30 coordinates given a Ricker wavelet, force vector, location and rock properties. Its spatial response maps interpolate compressed training simulations. At canonical +1.60 s, the model passes its own recent states to a graph of 512 regions. Canonical time equals physical time multiplied by the shear speed divided by 1700 m/s.')
para('Each region holds 224 proper orthogonal decomposition (POD) coefficients describing four local frames. A learned linear transition uses neighboring messages, four local history taps and effective P speed. A step produces two new frames at 40 ms spacing. Only predicted states enter later updates. The three-component volumes and vertical traces are read out for the requested times.')
title('Training introduces a second path')
para('At a point inside an uninterrupted rollout, the direct path takes the first 32 motion-weighted coordinates from all 512 blocks. Four global linear maps predict that representation in one jump at leads of 80, 160, 320 and 640 ms. The recurrent path takes 1, 2, 4 or 8 ordinary updates from the same time. It also retains earlier local histories.')
para('The direct maps use ridge regression on 416 snapshots from the 52 training simulations. A dual formulation fits the four maps with the same 416-by-416 Gram matrix. We hold the maps fixed while differentiating through their inputs. The prediction branches share an anchor time and have different access to the past.','key')
title('What the objective asks the model to learn')
para('Let p and q be the embedded recurrent and direct predictions at a given lead. The teacher supplies target t from the true future. In addition to relative state loss at every update, we penalize the squared lengths of p minus t, q minus t and p minus q. Both paths receive gradients. Each lead has its own projection from 32 to 16 features. The teacher moves 20% toward the online projection per update.')
para(f'All models receive 26 additional updates with four trajectories per batch. Each update differentiates through 11 to 16 recurrent steps. Relative teacher movement spanned {pc(shift.min())} to {pc(shift.max())} over the 12 lead and seed combinations. The smallest final singular value was {minimum:.4f}. These checks confirm movement and rank, while the control tests measure usefulness.','note')
link('Training equations, implementation and controlled comparisons',repo+'multiscale/README.md')
end()

start('03    /    Controls','What changes when the teacher moves?')
para('The 1E variants share the same inference dimensions and time sampling. The first five start from identical state-trained weights within each seed. The last two use corresponding upstream models without JEPA.','lead')
table([155,70,76,74,70,75],['Model','Full 3D','Late 3D','Late line','Worst 4','Shape'],
      [[models[a],pc(med('full',a)),pc(med(a=a)),pc(med('tail',a,'line')),
        pc(med('tail',a,'worst4')),pc(med('tail',a,'shape'))] for a in models],high=[1],h=19)
para('Worst 4 takes the largest error over five disjoint 160 ms tail windows per fit. Shape is the L2 distance after normalizing each field to unit norm. All other scores use the original amplitudes and times.','note')
title('Paired gains in late 3D accuracy')
comparisons=[('1E vs 1D JEPA','jepa','previous'),('JEPA vs no consistency','jepa','free'),
             ('JEPA vs frozen target','jepa','frozen'),('JEPA vs unprojected','jepa','plain'),
             ('JEPA vs state only','jepa','state'),('JEPA vs direct','jepa','direct'),
             ('JEPA vs fixed POD','jepa','fixed'),('State only vs its 1D start','state','previous_state')]
pairs=[]
for label,a,b in comparisons:
    p=pair(b,a)
    pairs.append([label,gp(p['gain'],3),f"{p['wins']} / 8",' to '.join(gp(v,3) for v in p['ci'])])
table([195,83,65,177],['Comparison','Gain','Wins','95% bootstrap interval'],pairs,high=[2,3],h=18)
para('Gain is the median of one minus the first error divided by the second within each shot. Positive favors the first. Intervals use 20,000 paired shot resamples. The three seeds stay together. These intervals describe eight designed cases.','note')
para('No consistency removes only the path-agreement term. Frozen holds the teacher at its initial value. Unprojected retains all 32 motion channels. State only drops both auxiliary branches. Direct and fixed use the unprojected objective with directly trained or fixed POD messages.','body')
para('For a JEPA-specific improvement we required at least 5% gain and seven wins against each of the frozen, unprojected, state-only, direct and fixed controls. We used the same threshold against no consistency to test the agreement term.','key')
end()

start('04    /    Diagnostics','Can the direct maps guide a rollout?')
para('After scoring we tested the four training-only predictors on true latent snapshots. These diagnostic forecasts receive information unavailable in deployment.','lead')
title('Direct prediction error in 32 common motion channels')
curve([[diag['training']['fit'][h] for h in leads],[diag['training']['deleted'][h] for h in leads],diagnostic('jump_matched')],
      ['52 training sources','Omit one source','Eight new sources'],[teal,blue,red])
para('Each point combines the same eight anchor times per shot, from +1.20 to +1.76 s on the canonical clock. Leads double at each tick. Omission removes every anchor belonging to a source from the ridge fit. The common 1C patch basis is retained.','note')
title('How much error builds up from a known history?')
table([196,81,81,81,81],['Six late target blocks','80 ms','160 ms','320 ms','640 ms'],
      [row('1D JEPA, 3D',diagnostic('previous_vol')),row('1E JEPA, 3D',diagnostic('jepa_vol')),
       row('No consistency, 3D',diagnostic('free_vol')),row('State only, 3D',diagnostic('state_vol')),
       row('Direct supervision, 3D',diagnostic('direct_vol'))],high=[2],h=19)
para('For each lead we provided a fresh exact history and scored two new frames per block. The same twelve 3D targets span canonical (+2.40, +2.88] s. The start changes with lead. Offline resampling can use future data. The 3D scores measure only new frames, whereas the 80 ms feature target above shares two frames with its input.','note')
para(f'The short-step model is substantially more accurate near the initial history than eight updates later. Removing the consistency term leaves the 640 ms result nearly unchanged at {pc(diagnostic("free_vol")[-1],3)} versus {pc(diagnostic("jepa_vol")[-1],3)}. The next page quantifies how much of the direct predictor error is unavoidable with its current outputs.','key')
end()

bounds=load('span')['median']
def bound(key):
    return [bounds[h][key] for h in leads]
start('05    /    Post hoc analysis','What can a direct predictor represent?')
para('A global jump predicts a weighted sum of 416 training targets. Even if we could choose the weights after seeing the correct late field, any part of the field outside their span would remain inaccessible.','lead')
title('A lower bound for this architecture')
para('For one lead, put the vectorized training targets in the rows of Y. The predicted feature vector has the form aY. Let P be the orthogonal projection onto the row space of Y. The squared distance from a true target y to any prediction aY splits into two nonnegative terms because their directions are orthogonal.')
para('<b>Squared error = squared distance outside the span + squared error inside the span.</b><br/>The first term is the squared length of y minus Py. It is independent of how the predictor chooses its coefficients.','key')
para('We computed the projection by double-precision QR for each lead. The experiment scores six late target tokens per shot and allows separate optimal coefficients for every token. The 16-channel version projects the training rows with the online head and compares them with targets produced by the teacher.')
title('Median late error and best attainable error')
table([196,81,81,81,81],['Quantity','80 ms','160 ms','320 ms','640 ms'],
      [row('Recurrent, 32 channels',diagnostic('jepa_feature')),row('Direct jump, 32 channels',bound('error32')),
       row('Minimum, 32 channels',bound('floor32')),row('Outside share, 32 channels',bound('fraction32')),
       row('Direct jump, 16 channels',bound('error16')),row('Minimum, 16 channels',bound('floor16')),
       row('Outside share, 16 channels',bound('fraction16'))],high=[3,6],h=19)
para('Outside share divides the squared projection residual by the actual squared error per shot and fit. It is a fraction of squared error, unlike the relative L2 errors above. The late targets are identical across columns. The shorter jumps use later starting states and have earlier last training targets.','note')
para(f'At 640 ms the direct predictor has {pc(bound("error32")[-1])} error in the common features. The best possible combination of its training rows still leaves {pc(bound("floor32")[-1])}. The recurrent path can generate new combinations across space. This bound applies only to these direct maps and does not bound JEPA as a learning approach.','risk')
link('Inspect the projection test and per-shot evidence',repo+'multiscale/results/span.json')
end()
start('06    /    Waveforms','Where does the recurrent model lose accuracy?')
para(f'{hardest} had the largest three-seed late volume error. The plots show seed 17 on that shot. The observed 3D error uses every spatial location and all three components, including motion outside this section.','lead')
title(f'{hardest}   /   Vertical displacement at +2.80 s')
image_row([v,u,u-v],['FD reference','1E JEPA','Residual, 2× display gain'],np.max(np.abs(v)),133,(1,1,2))
para('Depth increases downward from 64 to 2496 m. The section spans x = 0 to 3008 m at y = 1536 m.','note',4)
image_row([ref,pred,pred-ref],['Vertical receiver line','1E JEPA','Residual, 2× display gain'],np.max(np.abs(ref)),69,(1,1,2))
para('The line spans x = 0 to 3040 m at 160 m depth. Time increases downward from +2.42 to +3.20 s. Each row shares the FD peak as its color limit. Red is positive, blue negative and white zero. Display gain can clip residuals.','note',6)
title('Cost per complete shot')
rows=[]
for a in ('jepa','direct'):
    c=clock[a]['median']
    rows.append([models[a]]+[f'{c[k]:.3f} s' for k in ('initialize','forecast','seconds')]+[f'{c["speedup"]:.2f}×'])
table([137,104,94,87,98],['Warm model','Initialize','Continue','Total','FD / model'],rows,high=[1],h=20)
para(f'On one Apple silicon host we interleaved three warm trials per model and shot with a fresh FD run per shot. The FD times spanned {min(fd):.2f} to {max(fd):.2f} s. Initializing includes the source maps and early output. Continuation includes graph steps and readout. The median speed ratio uses paired times. Model loading, training and disk writes are excluded.','note')
para(f'The larger of the two deployment costs is shot initialization. Direct and JEPA training yield the same graph dimensions. The CPU ratio applies to the reported errors, with no equal-accuracy comparison established. Transfer to heterogeneous or anisotropic rocks remains untested here.','risk')
link('Download the interactive explorer to inspect every shot, seed and method',repo+'multiscale/Multiscale-Explorer.html')
end()
C.save()
