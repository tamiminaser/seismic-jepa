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
C = Canvas(str(HERE/'Spatial-Continuation.pdf'), pagesize=(612,792), invariant=1)
C.setTitle('JEPA for seismic forward modeling | Spatial continuation beyond training')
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
    text(L,768,'22 DEC 2026      /      SEISMIC JEPA     •     MILESTONE 1C',8.5,gray,True)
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

a=load('accuracy')
b=load('previous')
g=load('growth')
d=load('diagnostics')
t=load('timing')
bench=t['summary']
keys=list(a['base']['jepa']['shots'])
arms={'jepa':'Spatial JEPA','direct':'Direct training','white':'Whitened targets','frozen':'Frozen teacher','fixed':'Fixed POD messages','isolated':'No messages'}
def pct(x,n=2):return f'{100*x:.{n}f}%'
def median(w,m='volume',arm='jepa',study=a):
    return study[w][arm]['median'][m]
def single(k,w,m='volume',arm='jepa',study=a):
    return study[w][arm]['shots'][k][m]
def pair(other,m='volume'):
    return a['paired']['tail'][other][m]
def warm(arm,m):
    return bench[arm]['median'][m]
def row(arm,study=a):
    return [pct(median(w,m,arm,study)) for w,m in [('base','volume'),('full','volume'),('tail','volume'),('tail','line')]]
def lineplot():
    global y
    # Per-time-bin relative error. Reference energy and residuals are summed
    # over four consecutive frames before division.
    curves=[]
    for name,archive,color in [('Global JEPA','previous',gray),('No messages','isolated',red),('Spatial JEPA','jepa',teal)]:
        values=[]
        with np.load(OUT/('previous.npz' if archive=='previous' else 'observations.npz')) as z:
            for k in keys:
                scores=[]
                for seed in [17,43,83]:
                    tag=f'{k}_{"jepa" if archive=="previous" else archive}_{seed}_vol'
                    e=z[tag][:,40:].reshape(3,15,4).sum(2)
                    scores.append(np.sqrt(e[2]/e[0]))
                values.append(np.mean(scores,axis=0))
        curves.append((name,color,100*np.median(values,axis=0)))
    left=L+36
    width=472
    top=y+28
    height=123
    maximum=20*np.ceil(max(np.max(v) for _,_,v in curves)/20)
    def xcoord(t):return left+width*(t-.8)/2.4
    def ycoord(v):return top+height-height*v/maximum
    rect(xcoord(2.4),top,width/3,height,cream)
    for e in np.arange(0,maximum+1,40):
        rect(left,ycoord(e),width,.6,line)
        text(left-6,ycoord(e)+3,f'{e:.0f}%',8.5,gray,align='r')
    for s in [.8,1.2,1.6,2.,2.4,2.8,3.2]:
        text(xcoord(s),top+height+13,f'{s:.1f}',8.8,gray,align='m')
    for j,(name,color,values) in enumerate(curves):
        rect(left+149*j,y+7,14,2.5,color)
        text(left+149*j+20,y+11,name,9.6,color,True)
        C.setLineWidth(1.8)
        C.setStrokeColor(HexColor(color))
        for i,v in enumerate(values):
            x=xcoord(.88+.16*i)
            if i>0:C.line(xcoord(.88+.16*(i-1)),792-ycoord(values[i-1]),x,792-ycoord(v))
            C.setFillColor(HexColor(color))
            C.circle(x,792-ycoord(v),1.8,stroke=0,fill=1)
    y=top+height+32
    text((L+R)/2,y,'Seconds after source peak',9.7,gray,True,'m')
    y+=9

start('01   /   Findings','Can spatial JEPA predict the late wavefield?')
para('We tested whether exchanging information between 512 regions can carry an elastic wavefield beyond the time span used for training. The test used six new 3D shots with different source positions, force directions, pulse frequencies and material properties.','lead')
para(f'<b>Spatial exchange substantially improved continuation.</b> In the last 0.8 seconds, median three-component displacement error fell from {pct(median("tail",study=b))} with the earlier global model to {pct(median("tail"))} with spatial JEPA. Refitting the spatial model without messages yielded {pct(median("tail",arm="isolated"))} error.','key')
title('The advantage depends on the comparison')
table([160,84,88,94,94],['Method','To +2.0 s','To +3.2 s','Tail 3D','Tail line'],
      [['Earlier global JEPA',*row('jepa',b)]]+[[label,*row(arm)] for arm,label in arms.items()],high=[2],h=20)
para('Values are median relative L2 errors of signed displacement across shots. The first two columns cover all 3D samples from the start. The tail columns isolate (2.40, 3.20] s for the 3D volume and vertical receiver line. Predicting zero produces 100% error.','note')
para(f'JEPA improved on fixed principal component messages in all six shots. Direct training, fixed whitened targets and a teacher that never updates all had slightly lower median tail volume errors. The experiment supports learned spatial exchange, with no clear benefit from the moving teacher.')
title('Does the method match finite differences?')
para(f'All six shots met the original targets through +2.00 s. None met the 3% tail targets. A warm forecast with both outputs took {warm("jepa","seconds"):.2f} s compared with {bench["fd_seconds"]:.2f} s for the homogeneous finite-difference (FD) solver. The median paired speed ratio was {warm("jepa","speedup"):.2f}×. This comparison measures runtime at unequal late-wave accuracy.','risk')
para('All graph methods use the same solver-free DMDc model through +1.60 s on the canonical clock. The subsequent propagation is entirely local and latent. The experiment addresses continuation in homogeneous isotropic solids.','note')
link('Code, model weights and reproduction instructions',repo+'exchange/README.md')
end()

start('02   /   Time and space','Why a full-record score misses the failure')
para(f'The last 0.8 s contain weak but structured motion. Their median FD norm is {pct(d["median"]["tail_norm"])} of the norm through +2.00 s. Strong early arrivals dominate a single error over the record. The graph improves the weak part of the record substantially, yet a sizable gap remains.','lead')
title('Median 3D displacement error as the waves leave the volume')
lineplot()
para('Each point uses four consecutive 40 ms snapshots. We sum squared residuals and reference energy within that window, take the square root of their ratio and average over seeds before taking the median over shots. Shading marks the primary evaluation beyond training.','note')
title('P4 at +2.80 s, the shot with the largest tail error')
with np.load(OUT/'observations.npz') as z:
    u=z['P4_section']
    p=z['P4_jepa_17_section']
    image_row([u,p,p-u],['Finite differences','Spatial JEPA, seed 17','Prediction minus FD'],.6*np.abs(u).max(),133)
para('Vertical displacement in the x-z plane at y = 1536 m. Depth increases downward from 64 to 2496 m and x increases rightward from 0 to 3008 m. Orange indicates positive motion and blue negative. All panels use the same scale, clipped at 60% of the peak FD amplitude in this section.','note')
para(f'Extending the comparison to the stricter (2.60, 3.20] s interval gives {pct(median("after26"))} 3D error for spatial JEPA versus {pct(median("after26",study=b))} for the global model. The improvement persists away from the end of the training record.','key')
end()

start('03   /   Attribution','Does learning the target embedding help?')
para('JEPA learns a representation of an unseen future region. Its training target moves with the encoder. We varied how neighboring regions compress their messages and held the subsequent graph fit, data and output map fixed.','lead')
title('Paired reduction in tail error with spatial JEPA')
def comparison(label,m):
    r=pair(m)
    lo,hi=r['bootstrap']
    return [label,pct(r['median']),f'{r["wins"]} / 6',f'{pct(lo,1)} to {pct(hi,1)}',pct(pair(m,'line')['median'])]
table([148,78,61,139,94],['Compared with','3D gain','Wins','95% interval','Line gain'],
      [comparison(arms[m],m) for m in ('direct','white','frozen','fixed','isolated')],h=22)
para('Gain = 1 minus the JEPA error divided by the comparator error, evaluated within each shot. Positive values favor JEPA. The table gives medians of the paired gains. Wins and intervals refer to volume. Descriptive percentile intervals enumerate all 46,656 ordered bootstrap resamples of six shots. Seeds remain grouped.','note')
para('The prespecified criterion required at least 5% median gain and five wins against every matched control. Only the comparison with fixed POD messages cleared both thresholds among the matched alternatives. The isolated model uses fewer inputs. It tests whether spatial exchange matters.','risk')
title('The hardest comparison is a frozen teacher')
para('The frozen teacher starts at the same leading covariance directions as JEPA and stays there. With a moving teacher, tail volume error was higher on five of six shots. The direction of this comparison held across all three seed medians. With only six deliberately chosen cases, the evidence cannot establish a general ranking of training objectives.')
title('Shot-level errors on the same six source and medium combinations')
table([60,87,86,90,95,102],['Shot','To +2 s','Full record','Tail JEPA','Tail direct','Tail frozen'],
      [[k,pct(single(k,'base')),pct(single(k,'full')),pct(single(k,'tail')),pct(single(k,'tail',arm='direct')),pct(single(k,'tail',arm='frozen'))] for k in keys],h=19)
para('Every column gives relative 3D error. The first two use the JEPA continuation. The line comparisons were secondary. The apparent receiver advantage on the development cases did not carry through consistently to the new shots.','note')
end()

start('04   /   Methods','From a global source model to local states')
para('The propagator has two stages. A common source model generates the early state from rest. A learned spatial graph then advances the field without an FD solver, a reference prefix or feedback from decoded displacement.','lead')
title('1    Control the source and the initial state')
para('Reuse the 52 training simulations from the previous experiment. The canonical shear speed is 1700 m/s, the P speeds are 2800, 3050 and 3300 m/s and the simulation ends at +2.40 s. A source-dependent map interpolates compressed responses. Dynamic mode decomposition with control (DMDc) drives 30 global state variables from a known Ricker pulse.')
para('Let c = Vs / 1700. The canonical clock runs at c times physical time. At canonical +1.60 s, a linear contraction maps four global codes and their spatial factors directly into local embeddings. No true wavefield enters that operation. The scaled output interpolation has lookahead, so this is an offline forward model.')
title('2    Predict withheld future regions')
para('An 8 × 8 × 8 grid covers the volume. Each region represents four displacement frames over 5 × 6 × 6 sites, with the last depth plane replicated for packing. A common proper orthogonal decomposition (POD) maps 2160 numbers to 224. The six face neighbors send 112 coordinates each. The 20 edge and corner neighbors send 24 each.')
para('During training, a sender predicts a neighboring region’s future embedding at 160, 320 and 480 ms. A regularized covariance constraint prevents a constant representation. We eliminate linear prediction heads by least squares and solve for the leading predictive directions. After aligning the axes, the target encoder moves 30% toward the online encoder. Repeat eight times for each direction.')
para('Controls replace these targets with future POD coefficients, fixed whitened coefficients or the initial teacher. A fourth control sends the same leading POD components in all directions. With messages disabled, each region refits its own dynamics with no spatial inputs.')
title('3    Advance by 80 ms without decoding the state')
para('A ridge fit maps the current state and incoming messages to the next four-frame embedding. Only two frames are new. Six sets of weights distinguish top, bottom and interior regions with and without lateral edges. Local and face inputs also enter multiplied by an effective P-speed offset. All methods use four rounds of regularization against synthetic perturbations.')
para('After the rollout, the local basis reconstructs the new samples. A learned linear readout and temporal interpolation produce vertical motion at the receivers. The graph has no prescribed derivative stencil or time-stepping equation for the elastic system.','key')
link('Protocol, source roster and implementation',repo+'exchange/PROTOCOL.md')
end()

start('05   /   Diagnostics','The main error builds up during propagation')
m=d['median']
para('These retrospective tests use FD states only after the forecasts were scored.','lead')
title('What a more accurate starting state could recover')
table([242,166,112],['Experiment','Comparison interval','3D error'],[
    ['Actual free forecast','2.40 to 3.20 s',pct(m['actual'])],
    ['FD state at the handoff','2.40 to 3.20 s',pct(m['reference_handoff'])],
    ['FD handoff, no further resets','2.40 to 2.88 s*',pct(m['single_same_window'])],
    ['FD reset before every 80 ms advance','2.40 to 2.88 s*',pct(m['reference_resets'])],
    ['Encode and decode the true frames','2.40 to 3.20 s',pct(m['reconstruction'])]],left=2,h=21)
para('The first pair uses physical time. *The second pair uses 12 canonical frames after interpolation. The final row measures reconstruction loss on four-frame blocks in physical time.','note')
para(f'Supplying the true state once reduced median tail error by only {(m["actual"]-m["reference_handoff"])*100:.2f} percentage points. Over the shorter matched window, repeatedly resetting the history reduced error from {pct(m["single_same_window"])} to {pct(m["reference_resets"])}. Small single-step errors accumulate, or the four-frame state omits information needed in later steps. The test cannot separate these mechanisms.','key')
title('Runtime and numerical controls')
table([151,97,94,86,92],['CPU method','Initialize','Continue','Total','FD / model'],
      [[arms[k],*[f'{warm(k,m):.3f} s' for m in ['initialize','forecast','seconds']],f'{warm(k,"speedup"):.2f}×'] for k in ['jepa','direct','fixed']],h=20)
para(f'Three warm repetitions per shot and method, seed 17, rotated order. Each rebuilds the source map and returns both outputs. The paired speed ratios use one fresh FD time per shot, with a median of {bench["fd_seconds"]:.2f} s. Timings exclude disk output, training and one-time library setup ({t["setup_seconds"]:.2f} s). Separate medians need not add. One Apple silicon host was used.','note')
para('The 32 m fourth-order staggered-grid reference uses 1600 steps of 2.5 ms, a free surface and outgoing sides and base. Independent shorter runs matched the corresponding prefixes exactly. This checks implementation consistency. A convergence study for the late wavefield is still needed.')
title('Next test')
para('Compare training on longer rollouts with retaining more local history at matched cost. Test both against late waveforms and the same controls.','risk')
link('All scores and diagnostic evidence','https://github.com/tamiminaser/seismic-jepa/tree/main/exchange/results')
end()
C.save()
