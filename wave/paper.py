"""Typeset the follow-up from compact measurements. No synthetic scores."""
from pathlib import Path
import numpy as np
import json, csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from PIL import Image
from report import GROUPS
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
T=OUT/'tokens'
navy='#102f45';ink='#1c3342';gray='#506879';teal='#007161';red='#b15329';rule='#ccdbdf';mint='#e7f5f0'
pct=lambda x:f'{100*x:.2f}%'
read=lambda f:json.loads(f.read_text())
g=read(OUT/'summary.json')
b=read(T/'scores.json')
Z=GROUPS['Z']
control=g['Z']['medians']
token=b['Z']['medians']
gap=g['Z']['pairs']['jepa_vs_field']
shots=read(HERE/'blind/design.json')
with (OUT/'scores.csv').open() as f:
    scores={(r['case'],r['method']):r for r in csv.DictReader(f)}
with np.load(T/'isolated_errors.npz') as a:
    iso=np.array([np.sqrt(a[k][2].sum()/a[k][0].sum()) for k in Z])
comm=np.median(1-np.array([b['Z']['rows'][k]['jepa']['volume'] for k in Z])/iso)
bench=read(OUT/'timing.json')
def timing(method):
    return np.array([np.median(row[method]) for row in bench.values()])
C=Canvas(str(HERE/'Spatial-Propagation.pdf'),pagesize=(612,792),invariant=1)
C.setTitle('Spatial latent propagation in 3D elastic media | A controlled JEPA experiment')
C.setAuthor('Seismic JEPA research project')
def text(x,y,v,size=10,col=ink,bold=False,align='l'):
    C.setFont('Helvetica-Bold' if bold else 'Helvetica',size);C.setFillColor(HexColor(col))
    {'l':C.drawString,'r':C.drawRightString,'m':C.drawCentredString}[align](x,792-y,str(v))
def line(x,y,r):
    C.setStrokeColor(HexColor(rule));C.setLineWidth(.65);C.line(x,792-y,r,792-y)
def box(x,y,w,h,c):
    C.setFillColor(HexColor(c));C.rect(x,792-y-h,w,h,stroke=0,fill=1)
def start(tag,title):
    global y
    text(48,38,'SEISMIC FORWARD MODELING     /     RESEARCH REPORT',9,teal,True)
    text(564,38,tag,9,gray,True,'r');line(48,48,564)
    text(48,83,title,20.5,navy,True);y=98
def end():
    print(C.getPageNumber(),round(y))
    assert y<=747
    line(48,749,564);text(48,768,'Spatial latent propagation in 3D elastic media',9,gray)
    text(564,768,C.getPageNumber(),10,teal,True,'r');C.showPage()
def sub(s):
    global y
    y+=17;text(48,y,s,13.1,navy,True);y+=7
def para(s,small=False,key=False):
    global y
    pad=10 if key else 0
    body=ParagraphStyle('base',fontName='Helvetica' if small or key else 'Times-Roman',
        fontSize=9.6 if small else 10.7 if key else 11.75,
        leading=12.5 if small else 15.35,textColor=HexColor(gray if small else navy if key else ink))
    p=Paragraph(s,body)
    _,h=p.wrap(516-2*pad,750)
    if key:box(48,y,516,h+2*pad,mint)
    p.drawOn(C,48+pad,792-y-h-pad)
    y+=h+2*pad+9
def table(widths,head,rows,hi=(),height=19):
    global y
    assert sum(widths)==516
    for j,row in enumerate([head]+rows):
        assert len(row)==len(widths)
        x=48
        if j in hi:box(x,y,516,height,mint)
        for i,(w,v) in enumerate(zip(widths,row)):
            assert C.stringWidth(str(v),'Helvetica-Bold',9.1)<=w-4,(v,w)
            text(x+3 if i==0 else x+w-3,y+height*.69,v,9.1,teal if j==0 else navy,j==0 or j in hi,'l' if i==0 else 'r')
            x+=w
        y+=height
        if j==0 or j==len(rows):line(48,y,564)
    y+=8
def sec(a,r):
    x=np.clip(a/r,-1,1)[:,:,None]
    pal=250+(np.where(x>0,[166,64,19],[21,74,123])-250)*abs(x)
    return ImageReader(Image.fromarray(pal.astype('uint8')).resize((480,390),Image.Resampling.BILINEAR))
def err(m,metric='volume'):return pct(m[metric])
def score(m):return f'{100*control[m]["volume"]:.3f}%'
def times(m):return f'{np.median(timing(m)):.3f} s'

start('TRANSFER   /   SYNTHETIC VTI','Spatial latent propagation in 3D elastic media')
text(48,113,'What changes when neighboring blocks exchange wave information?',14,teal,True)
y=132
para('In seismic forward modeling, a change below the source can affect a receiver above it. Independent predictors restricted to the direct path cannot represent this effect. We trained two spatial recurrences from rest and asked a second question. Does a Joint Embedding Predictive Architecture (JEPA) improve the evolution of the wavefield once spatial interaction is available?')
sub('Two meanings of latent propagation')
para('<b>Learned patch dynamics.</b> Each token compresses two samples along each spatial axis and all three displacement components. Only tokens circulate between sites and time steps. The model learns the transition from examples without a finite-difference update. The output volume is decoded after the rollout.')
para('<b>Physics-structured dynamics.</b> A second network mixes local modes on a compressed lattice. It learns spatial filters, material pooling and temporal memory under strong elastic constraints. Its recurrence is mathematically related to a reduced finite-difference (FD) scheme. We classify it as a hybrid even though the code is standalone.')
sub('Six new shots, three new geological families')
table([202,98,106,110],['Method','Volume error','Late error','Median time'],
    [[name,f'{100*row["volume"]:.3f}%',f'{100*row["late"]:.3f}%',times(m)] for name,row,m in [
        ('Patch tokens with JEPA',token['jepa'],'token'),
        ('Structured with JEPA',control['jepa'],'jepa'),
        ('Structured with waveforms',control['field'],'field'),
        ('Reduced FD with waveforms',control['control_field'],'control'),
        ('Fixed reduced FD',control['control_fixed'],'fixed')]],(1,2))
para('Errors are medians over Z1 to Z6. Timing uses separate shots X01, X08 and X10 on the same CPU. The token path returns a volume only. Other timed methods also return a receiver line.',True)
para(f'<b>Finding.</b> Restoring spatial links in the learned patch model reduced paired error by {pct(comm)} at the median. Its JEPA error was {err(token["jepa"])} versus {err(token["pod"])} with proper orthogonal decomposition (POD). Changing only the training objective of the hybrid from waveform to JEPA gave a paired reduction of {gap["median_pct"]:+.3f}%. The evidence supports spatial interaction. It does not establish a competitive advantage attributable to JEPA.',key=True)
para('All results are synthetic and relative to the numerical reference. The six new cases use the same grid, material classes and pulse family. No data from an evaluation shot enter the trained models.',True)
end()

start('DESIGN','How the test separates geometry from learning')
para('The reference solves linear 3D elasticity on a 3.072 by 3.072 by 2.560 km domain with 32 m cells and a 2.5 ms step. Rock properties vary spatially. Vertical transverse isotropy (VTI) uses density, vertical P and S speeds and three Thomsen parameters. The top is traction-free and the padded sides and bottom use outgoing conditions.')
para('Each model receives lithology, rock properties, source position, a force vector or symmetric moment tensor and a Ricker peak frequency. The 72 m smoothed load begins at negative 0.8 s relative to the peak. We score three components at 89,856 sites every 40 ms for 70 frames through 2.0 s. A supplemental vertical gather contains 96 receivers at 160 m depth every 20 ms.')
sub('A separate test set')
table([169,77,78,90,102],['Case and structure','Depth (m)','Peak (Hz)','Source','Changed cells'],
    [[k+'   '+q['family'].capitalize(),q['xyz_m'][2],f'{q["hz"]:.2f}','Force' if k in ['Z1','Z3','Z5'] else 'Couple',pct(q['nearest_dev_change'])] for k,q in shots.items()])
para('Changed cells count different rock labels relative to the nearest original training or validation model. The cases comprise carbonate reefs, an angular unconformity, and branching dikes with a sill. Each includes one oblique force and one double couple. The latter mechanism is absent from training. Frequency bands overlap.',True)
sub('Training and blinding')
para('We use nine simulations in six development media, including three additional deep forces. Two separate shots select penalties. The six Z cases have distinct positions, mechanisms, frequencies, material tables and structural generators. Their simulations were generated alongside training. Their scores were withheld from model selection. The older X and Y sets informed the design and count as retrospective tests.')
sub('What would establish an advantage?')
para('For each shot, E is the norm of predicted minus reference displacement divided by the reference norm. The late metric renormalizes frames after 0.80 s. A zero forecast scores 100%. We compute 100 times (1 minus the ratio of paired errors) on each shot before taking the median. Positive values favor the proposed change.')
para('The internal rule requires a 5% median reduction, positive medians in all three families and no worse median late or receiver error. Superiority also requires beating the best competitive control at comparable cost. The patch model lacks an independent receiver output and cannot pass the entire rule. The design is small and internally held out. It has no independent preregistration.',key=True)
end()
start('MODEL A','Learning a 3D recurrence without a solver')
para('An empirical operator turns each two-by-two-by-two block of three-component samples into ten real features. We repeat the deepest sampled layer to make the depth count even. A time slice has 20 by 24 by 24 blocks, so a latent frame stores 115,200 values. Two frames of history evolve from zero. Each prediction uses the past and current codes.')
sub('What is learned')
para('A shared linear encoder sees 24 values. A linear head takes codes of the current block, its previous state and its six face neighbors. It predicts the target code two frames ahead. That code comes from an exponential moving average of the encoder with update fraction 0.025. A covariance penalty discourages collapse. The prediction target is withheld. The predictor and encoder train for 1,800 AdamW updates on training examples.')
para('We fit a least-squares decoder to the training corpus, changing coordinates by QR so the synthesis columns are orthonormal. For a raw patch x and decoder D, the best code for reconstruction would be the projection D transpose x. An empirical encoder generally differs from this projection. Low embedding error alone cannot certify a good reconstructed seismogram.')
sub('How a forecast advances')
para('For each block i and time n the shared linear map receives 43 ten-dimensional vectors. They include two local codes, 26 neighboring codes, eight speed-weighted copies, six material or surface gates multiplied by the current code, and one encoded smoothed source. Boundary indices are clamped. The traction-free and outgoing responses must be learned from training in this model. No explicit boundary operator is applied.')
box(48,y,516,38,mint)
text(60,y+16,'430 inputs per block',10.2,navy,True)
text(196,y+16,'4,300 fitted coefficients',10.2,navy,True)
text(358,y+16,'10 next-state features',10.2,navy,True)
text(60,y+30,'The same matrix acts at all 11,520 sites for 70 updates. Only the final readout uses the decoder.',9,gray)
y+=48
para('Ridge regression on 126,000 sampled transitions estimates the matrix. We select the penalty on complete free rollouts of both validation shots. Candidate fits that exceed 1,000 in absolute latent magnitude are flagged during selection. Production forecasts are never rescaled to the measured amplitude.')
sub('What the controls isolate')
para('We replace the representation with POD, direct prediction of future samples, or reconstruction of the present. The encoder experiments have matched examples, transition structure and penalty grids. The output width of the pretraining head differs with the target. Preserving each component mean adds a separate variant with three fixed directions and seven learned ones. No method uses a reference trajectory at inference.')
para('This model performs genuinely learned spatial exchange. Its linearity in forcing follows by induction because the material gates are fixed per Earth and the transition and decoder have no bias.',key=True)
end()

start('MODEL A   /   RESULTS','What spatial exchange contributes')
para('We removed all 26 neighboring codes and the six speed-weighted neighbor copies. We then refitted the remaining coefficients and selected the penalty again. The JEPA encoder, decoder, training transitions and geology inputs were otherwise unchanged. This secondary ablation compares two ways of using the same representation.')
table([66,90,81,86,96,97],['Case','Isolated','JEPA','POD','Direct future','JEPA + mean'],
 [[k,pct(iso[i]),*[err(b['Z']['rows'][k][m]) for m in ['jepa','pod','future','jepa_mean']]] for i,k in enumerate(Z)]+
 [['Median',pct(np.median(iso)),*[err(token[m]) for m in ['jepa','pod','future','jepa_mean']]]],(7,),15)
para('Relative volume error. All methods except the isolated ablation use the same neighborhood.',True)
win=sum(iso[i]>b['Z']['rows'][k]['jepa']['volume'] for i,k in enumerate(Z))
para(f'Interaction improved {win} of six forecasts. The median paired reduction was {pct(comm)}. Yet the JEPA model retained only {pct(token["jepa"]["rms_ratio"])} of reference RMS at the median. Its late error reached {err(token["jepa"],"late")}. It was less accurate than predicting zero motion in the late window by this metric.')
sub('Does the representation explain the gain?')
para('JEPA won two of six shots against POD and three against direct-future pretraining. The respective median paired gains were -1.45% and +2.63%. Changing JEPA seeds gave median errors of 91.75%, 92.08% and 90.02%. A reconstruction-trained encoder reached 91.45%. Adding the three means improved JEPA on all six shots, and improved direct-future training too.')
sub('Can the tokens detect a buried reflector?')
para('In the three earlier paired Earth models we measured changes throughout the sampled volume at or above source depth. Without neighbor exchange the predicted change was exactly zero. With exchange the model recovered 7.6 to 10.0% of the norm of the true change. Its change error remained between 100.2% and 101.9%. A detectable reaction is insufficient for accurate reflection modeling.')
sub('An unsuccessful attempt to improve long rollouts')
para('After seeing the token results, we refitted six models with a mixture of exact training contexts and contexts produced by one to three autoregressive steps. The original validation trajectories rejected all six refits. Those experiments remain in the archive. We made no checkpoint changes based on the Z scores.')
para('On the twelve historical X tests, the new patch JEPA model reached 87.82% median error. The prior sitewise JEPA models reached 134.20% with six examples and 58.98% with nine. Spatial interaction alone does not ensure a competitive forecast.',key=True)
end()

start('MODEL A   /   ERROR BUDGET','Could perfect token prediction close the gap?')
proj=read(T/'projection.json')
bounds=proj['optimal_per_shot_lower_bound']['medians']
para('For this post hoc test alone, we gave each decoder the true held-out displacement and asked for its best possible representation. Each block has 24 observed entries and a ten-dimensional linear readout. We project the true block onto the span of that readout. The last depth plane uses only its twelve observed entries, so the duplicate layer gets no weight.')
sub('Separating lost information from errors in the predicted state')
para('Let P project onto the decoder range, x denote the reference and y the forecast in that range. The residual x minus Px is orthogonal to Px minus y. Their squared norms add exactly to the squared forecast error, up to floating-point roundoff. The first term is irreducible for the chosen readout. The second combines errors in the source encoding, the evolution and the predicted coordinates.')
table([150,82,92,88,104],['Readout','Floor','In span','Forecast','In-span share'],
    [[name, pct(proj[m]['medians']['floor']),pct(proj[m]['medians']['in_span']),
      err(token[m]),pct(proj[m]['medians']['fraction_in_span'])] for m,name in [
       ('jepa','JEPA'),('pod','POD'),('future','Direct future'),('reconstruct','Reconstruction'),('jepa_mean','JEPA + mean')]],(1,))
para('The first three numerical columns show relative L2 errors. The share uses squared error. We take medians independently across the six shots, so the displayed medians need not satisfy the per-shot identity.',True)
sub('A lower bound for any shared linear block readout')
para('We next relaxed two constraints. We allowed a different optimal basis for each shot, chosen after seeing its entire reference, and gave the last plane zero error. For complete blocks we summed the eigenvalues discarded by a rank-r projection of the uncentered reference Gram matrix. Dividing by full reference energy and taking the square root gives a lower bound for each shot. The median preserves this ordering.')
ranks=[8,10,12,13,14,15,16,20]
table([116]+[50]*8,['Rank per block',*ranks],[['Median bound',*[pct(bounds[str(r)]) for r in ranks]]],(1,))
para(f'The rank-ten lower bound is {pct(bounds["10"])} even with hindsight. Beating the {score("initial")} structured baseline requires at least 15 features under this readout design. This condition is necessary and may still be far from sufficient. It does not restrict overlapping, nonlinear or spatially varying decoders.',key=True)
para(f'The fixed JEPA decoder leaves a {pct(proj["jepa"]["medians"]["floor"])} floor. At the same time, {pct(proj["jepa"]["medians"]["fraction_in_span"])} of squared error lies inside its span at the median. A wider decoder alone is unlikely to rescue this rollout. A subsequent design should first verify the readout floor and then test whether propagation preserves the phase and amplitude of the representable motion.')
end()

start('MODEL B','How much does elastic structure buy?')
para('The second model keeps two frames of filtered vector coefficients and two memory channels at each node of a 73 by 73 by 96 padded lattice. Horizontal spacing is 64 m and vertical spacing is 32 m. A projected node represents four original horizontal cells. There are 4,092,672 dynamic scalars versus 9,437,184 in the two padded displacement states of the reference. Neither count includes temporary messages, coefficients or stored outputs.')
sub('Filtered forcing and learned interactions')
para('The source adapter supplies the current pulse minus 0.93 times the previous pulse. A decoder reverses this filter and interpolates at requested locations. Decoded fields never drive subsequent predictions. The latent update mixes two lagged states with six transient message groups and two recurrent accumulators for common and differential horizontal motion. Each accumulator moves 15.5% toward its current input per tick.')
para('The horizontal message kernels have three antisymmetric pairs at half-cell offsets. Initial coefficients fit a band-limited translation response with a fixed low-frequency slope. Training adjusts the remaining coefficients separately for normal and transverse motion. Local gates depend on the VTI stiffnesses, density and a learned contrast-dependent mixture of the central lithology with surrounding material. The full record takes 700 ticks of 4 ms.')
para('<b>Classification matters.</b> Linearity makes the temporal filter commute with the state update. Changing this filter alone is a reparameterization. The paired convolution structure, vertical differences, elastic contractions, time recurrence and boundary rules impose a reduced wave solver. Although this program runs independently, we do not count its accuracy as evidence for solver-free learned dynamics.',key=True)
sub('A matched test of JEPA as an objective')
para('The training signal comes from paired adjacent sites, three components and ten frames. A network maps 60 numbers to 16 features through a 64-unit SiLU layer. A 48-unit prediction head estimates the moving-average target on the next nonoverlapping packet. Each packet normalizes separately. After 1,200 updates the three teachers had validation effective ranks of 14.23 to 14.39. Their normalized prediction errors were 0.63 to 0.66 versus 1.37 to 1.38 for shuffled targets.')
para('We perturb 21 independent parameters one at a time for all eleven development shots. A bounded linearized least-squares update fits the final weights using nine shots and two for validation. The JEPA objective differentiates the frozen encoder at the predicted packet. The control fits raw waveforms. Both use identical sensitivities and the same five penalties. We test selected parameters in full nonlinear parameter rollouts.')
para('Additional controls use a direct-future encoder, POD or a random orthonormal projection. We average normalized losses across the three teachers. No teacher is needed for a new simulation.',True)
end()
start('MODEL B   /   RESULTS','Changing only the prediction target')
para('Same graph, same forcing, same 21 adjustable coordinates, same search budget. Each column reports the error of a complete forward run. Lower values indicate a better match to the reference.')
cols=['field','jepa','future','pod','random','control_field','control_fno']
table([54,60,56,62,55,66,81,82],['Shot','Field','JEPA','Future','POD','Random','Prior field','FD + FNO'],
    [[k,*[f'{100*float(scores[k,m]["volume"]):.3f}' for m in cols]] for k in Z]+
    [['Median',*[f'{100*control[m]["volume"]:.3f}' for m in cols]]],(7,),17)
para('All entries in percent. Prior field is the previous waveform-trained reduced solver. The temporal Fourier neural operator (FNO) corrects a tuned coarse solution. It has no line output. This control does not represent all source-to-volume neural operators.',True)
lo,hi=gap['conditional_bootstrap_pct']
para(f'The JEPA fit won {gap["wins"]} of six full-volume comparisons against the matched waveform model. Its median paired reduction was {gap["median_pct"]:+.3f}%. Resampling two shots within each of three families gives a conditional 95% percentile interval of [{lo:+.3f}%, {hi:+.3f}%]. We enumerate all 64 ordered outcomes. This interval cannot estimate variability across the population of geological families.')
sub('How stable is the difference?')
gain=', '.join(f'{g["Z"]["pairs"][m+"_vs_field"]["median_pct"]:+.3f}%' for m in ('jepa27','jepa63','jepa109'))
para(f'Separate teachers trained with seeds 27, 63 and 109 gave paired gains of {gain}. These tests share the same wavefields. On the historical X set the JEPA and waveform errors were {err(g["X"]["medians"]["jepa"])} and {err(g["X"]["medians"]["field"])}. On the Y set they were {err(g["Y"]["medians"]["jepa"])} and {err(g["Y"]["medians"]["field"])}.')
sub('When the geology changes below the source')
table([134,94,94,92,102],['Lens pair','Sitewise','Structured','Waveform','Prior field'],
    [[k,*[err(q[m],'line') for m in ('control_modal_ema','jepa','field','control_field')]] for k,q in g['lens'].items()])
para('Change error is the norm of the error in the predicted difference divided by the norm of the difference between the two reference gathers. Here we use the vertical line, whereas the patch-model test uses the upper volume. The independent modal model sees identical direct paths and predicts zero change.',True)
para(f'Before fitting the graph parameters, median error was {score("initial")}. A conventional fixed reduced solver reached {score("control_fixed")}. The two structured fits are close to each other. The measured gains are insufficient to support replacing waveform training with JEPA.',key=True)
end()

start('WAVEFIELDS','What arrives at 0.80 seconds?')
para('Vertical displacement on the nearest sampled inline plane to each source, using a shared linear amplitude scale within each row. The left column shows the numerical reference. The two center columns show the models trained with JEPA. The rightmost column shows the structured error at ten times its amplitude.')
with np.load(OUT/'forecast.npz') as a,np.load(T/'measurements.npz') as r:
    for j,name in enumerate(['Reference','Patch tokens','Structured','10x structured error']):
        text(109+131*j,y+10,name,9.5,teal,True,'m')
    y+=20
    for k in ['Z1','Z4','Z6']:
        q=shots[k]
        ref=a[k+'_ref_slice']
        tok=r[k+'_jepa_slice'];pred=a[k+'_jepa_slice']
        v=float(abs(ref).max())
        text(48,y+10,k+'    '+q['family'].capitalize(),10,navy,True)
        text(564,y+10,f'{q["hz"]:.2f} Hz    /    depth {q["xyz_m"][2]:,} m    /    range +/- {v:.3f}',9,gray,False,'r')
        y+=16
        for j,x in enumerate([ref,tok,pred,10*(pred-ref)]):
            C.drawImage(sec(x,v),48+131*j,792-y-99,122,99)
        y+=112
para('Blue is negative displacement, white is zero and rust is positive. Saturated values are clipped. The x axis runs left to right from 0 to 3.008 km. Depth increases downward from 0.064 to 2.496 km. Units are those of the simulation. Full-volume scores include all three components, times and sites.',True)
para('A snapshot does not measure phase error across a trace. The encoded model can place energy close to the source while missing weak arrivals farther away. The strict comparison uses complete forecasts, with no reference-derived gain, lag correction or synchronization.',key=True)
end()

start('COMPUTATIONAL COST','Speed at what accuracy?')
para('We time three shots with the same source and output geometry used for each method. Each path runs once to warm up and twice per case in alternating order. Times include material processing, spatial evolution and output construction, excluding process startup, file output and scoring. A patch run includes the post-rollout volume decoder. The structured code decodes filtered features during propagation without feeding them back.')
table([188,82,82,82,82],['Path','X01','X08','X10','Median'],
    [[label,*[f'{x:.3f}' for x in timing(m)],f'{np.median(timing(m)):.3f}'] for m,label in [
    ('token','Learned patch model'),('jepa','Structured JEPA'),('field','Structured waveform'),
    ('control','Prior waveform solver'),('fixed','Fixed reduced solver'),('archived_fd','Direct FD (historical)')]],(1,2))
para('Seconds per shot on an Apple Silicon CPU. The last row comes from the earlier run on the same machine. Thermal load, parallel scheduling and simulator configuration can change times. Treat cross-run ratios as indicative. The timed patch method returns only a volume. No result here establishes GPU performance.',True)
sub('Where the cost goes')
para('The learned model performs one 430-by-10 matrix application per block per frame. The graph and FD variants use more time steps. The learned model can generate a 3D record quickly, but its accuracy is far from that of the reduced solver. Within the structured pair the inference operations are identical. Changes to the teacher cannot remove any of these operations.')
with np.load(OUT/'gram.npz') as a:seconds=sum(float(np.sum(a[k])) for k in a.files if k.endswith('_seconds'))
para(f'The structured comparison used 242 shared development rollouts, totaling {seconds:.0f} seconds of internal timers under varying system load. This excludes the reference bank, pretraining, model search and scoring. Frozen weights carry over to all new media. We have no demonstrated survey-scale break-even point.')
sub('Independent checks')
smoke=read(OUT/'smoke.json')
para(f'Using only the Z1 Earth and source files, we applied an oblique force, a double couple, and the sum at identical position and frequency. Relative superposition errors were {smoke["tokens"]:.2e} for the tokens and {smoke["structured"]:.2e} for the structured model. Extending the latter to 5.6 s total gave a maximum sampled vector-state norm in the second half of {pct(smoke["structured_tail_ratio"])} of the first-half maximum. This single decay check cannot certify stability.')
para('Conclusion. Spatial communication improves the patch model. Elastic structure yields the accurate forecasts in this comparison. Neither result establishes a transferable, accurate, solver-free JEPA advantage. The crucial acceptance test remains lower latency at matched accuracy and a reproducible improvement over the same operator without JEPA.',key=True)
end()
start('CONTEXT AND REPLICATION','How to interpret and reproduce this test')
sub('What is distinctive here?')
para('Predicting masked representations is established in I-JEPA [1] and has been extended to parametric PDE dynamics in PDE-JEPA [2]. Learned local stencils have precedents in PDE-Net [3] and FINO [4]. Neural operators have also modeled 3D seismic response in both the frequency domain [5] and with source-conditioned architectures [6]. These papers use different outputs, data and computational budgets. We make no cross-paper numerical ranking or priority claim.')
para('Our experiment places a directly learned 3D recurrence beside a physics-constrained one under common forcing and geology. It separates a benefit of spatial communication from a benefit of the learning target. The low errors of the hybrid would give a misleading impression if attributed to the unconstrained patch model.')
sub('Limits on external validity')
para('There are nine training trajectories and two validation shots. The six new cases vary multiple factors together. All media are solid, with a vertical symmetry axis and fixed numerical sampling. The model has no evidence for tilted or general anisotropy, high exploration frequencies, attenuation, unknown source signatures or field observations. The prior FD controls retain their archived training budgets. Different supervision budgets matter when interpreting architectural rankings.')
sub('Reproducible evidence')
para('The repository includes all checkpoints, compact sufficient statistics, reference energy summaries, waveform differences, benchmark trials and explicit input generators. The primary model code accepts a new medium without loading wavefield files. The protocol describes the paired test. The isolated refit, mean constraints and rollout refinements are secondary analyses.')
for label,path in [('Run the models and verify the scores','wave/README.md'),('Review the six geological designs','wave/BLIND.md'),('Read the earlier sitewise study','Seismic-JEPA.pdf')]:
    text(48,y+10,label,10,teal,True)
    C.linkURL('https://github.com/tamiminaser/seismic-jepa/blob/main/'+path,(48,792-y-14,360,792-y+1))
    y+=17
sub('Selected references')
for i,(src,url) in enumerate([
    ('Assran et al. (2023). Self-supervised learning from images with a joint-embedding predictive architecture. CVPR.','https://arxiv.org/abs/2301.08243'),
    ('Tan et al. (2026). PDE-JEPA. Preprint, arXiv 2609.34715.','https://arxiv.org/abs/2609.34715'),
    ('Long et al. (2018). PDE-Net. Learning PDEs from data. ICML.','https://arxiv.org/abs/1710.09668'),
    ('Cheng et al. (2025). PDE solvers should be local. Preprint, arXiv 2509.26186.','https://arxiv.org/abs/2509.26186'),
    ('Zou et al. (2024). Deep neural Helmholtz operators for 3D elastic wave propagation and inversion. GJI.','https://doi.org/10.1093/gji/ggae342'),
    ('Lehmann et al. (2025). Multiple-input Fourier neural operator for source-dependent 3D elastodynamics. JCP.','https://doi.org/10.1016/j.jcp.2025.113813')]):
    para(f'<a href="{url}" color="{teal}">[{i+1}]</a>  {src}',True)
end()
C.save()
