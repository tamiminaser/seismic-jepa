"""Regenerate the dated literature brief and its input-only architecture check."""
import csv
import re
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reach import audit

HERE = Path(__file__).resolve().parent
with (HERE/'sources.tsv').open(encoding='utf-8') as f:
    sources = list(csv.DictReader(f, delimiter='\t'))
assert [int(s['id']) for s in sources] == list(range(1,34))
rows = audit()
navy, ink, gray = '#113547', '#1B3947', '#45606E'
teal, blue, red = '#006D63', '#285A90', '#AE4527'
mist, line, mint, cream = '#F0F5F7', '#C2D3D8', '#E5F4EF', '#FCF1E9'
repo = 'https://github.com/tamiminaser/seismic-jepa/blob/9f778389ae142ea52dc606e9e87650409d045703/'
C = Canvas(str(HERE/'JEPA-Seismic-Review.pdf'), pagesize=(612,792), invariant=1)
C.setTitle('JEPA for seismic forward modeling | An evidence review and a proposed test')
C.setAuthor('Seismic JEPA research project')
y=0
used=set()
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
    text(66,33,'SEISMIC FORWARD MODELING     /     EVIDENCE REVIEW',9,teal,True)
    text(R,33,tag.upper(),9,gray,True,'r')
    rule(45)
    text(L,79,title,sz,navy,True)
    y=94
def end():
    print(C.getPageNumber(),round(y))
    assert y<=746,(C.getPageNumber(),y)
    rule(750)
    text(L,768,'21 DEC 2026      /      SEISMIC JEPA     •     LITERATURE AND DESIGN',8.5,gray,True)
    text(R,768,f'{C.getPageNumber():02d}     /     12',9,teal,True,'r')
    C.showPage()
def title(s):
    global y
    y+=16
    text(L,y,s,13.4,navy,True)
    y+=7
def linkref(m):
    i=int(m.group(1))
    used.add(i)
    return f'<a href="{sources[i-1]["url"]}" color="{teal}"><b>[{i}]</b></a>'
def para(s,style='body',gap=9):
    global y
    s=re.sub(r'\[(\d+)\]',linkref,s)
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

start('Decision brief','Can JEPA improve seismic forward modeling?')
para('The best next experiment would give a learned wavefield enough spatial reach, then test whether predicting future representations helps preserve phase and weak reflections in unfamiliar geology.','lead')
para('<b>Recommendation.</b> Keep JEPA in the study. Change the order of the tests. First establish that a common architecture can transmit the fastest waves and reconstruct the required output. Then compare JEPA and direct waveform training on that same architecture.','key')
title('Three findings change the next experiment')
para('<b>1. Fast waves can outrun our current network.</b> A local token change moves at most one 128 m block per axis every 40 ms. That gives 3.2 km/s of axial reach. In the six existing tests, the fastest horizontal compressional speeds range from 5.10 to 5.30 km/s. Published work on learned wave solvers anticipated this problem. Page 4 checks it directly in our code. [8] [9]')
para('<b>2. Predicting features is only part of the story.</b> In the closest wave experiment, PDE-JEPA reduced mean relative error on unseen speed and damping settings from 50.2% to 32.1% after aligning trajectories, then to 15.7% with structured dynamics. All three models used JEPA. This comparison measures the value of the additions. [7]')
para('<b>3. A fast rollout can still lose the signal.</b> Our solver-free model took 0.133 s per volume on three timing shots. On six separate test shots its median error was 91.75%. Its best possible fixed-decoder error was 10.29%. Correcting transport and correcting the representation are separate requirements.')
title('How the existing project compares')
table([236,100,184],['Existing method','Volume error','Interpretation'],[
    ['Learned blocks with JEPA','91.75%','Fully latent'],
    ['Same update with POD features','91.69%','Fixed-basis control'],
    ['Structured filters before fitting','2.257%','Strongest listed median'],
    ['Structured filters with JEPA','2.285%','Reduced elastic stencil'],
    ['Structured filters with waveform loss','2.288%','Matched training control']],1,(3,),18)
para('The table reports median relative L2 on six internal Z shots over all three displacement components, 70 frames and 89,856 sites. POD means proper orthogonal decomposition. These project values are separate from the published benchmarks.','note')
para('<b>Scope.</b> This is a targeted review of 33 records, including a withdrawal and a dataset. The only new calculation checks spatial support using existing inputs. No new simulation or model training was performed.','key')
end()

start('Prior work','What has already been done in seismology?')
para('A Joint Embedding Predictive Architecture (JEPA) learns to predict the representation of a withheld observation. A seismic application also needs a law for advancing the state and a way to recover signed motion in physical coordinates.','lead')
title('A narrower research gap')
para('I found work that applies JEPA to seismic signals, a geophysical proposal for masked subvolume prediction, and a learned simulator for damped scalar waves. I found no verified report combining all five conditions below. This is a scoped search result. Unindexed papers and conference work may exist.')
para('<b>Required together</b>   A prescribed source from rest, spatially varying anisotropic 3D elasticity, a purely latent rollout, full three-component interior fields on unseen Earth models, and a controlled improvement attributable to the JEPA objective.','key')
title('What the closest seismic records establish')
para('<b>Seis-JEPA.</b> The ICCTA 2026 program lists Fakhr’s study of seismic representation learning under severe class imbalance. The project description reproduced in search results identifies wildlife monitoring from ground vibrations. The program verifies the presentation listing. I did not use performance numbers from this record. [3]')
para('<b>Geophysical representation learning.</b> Sheng and colleagues propose predicting the embeddings of neighboring seismic subvolumes. SeisLM uses contrastive waveform learning for event detection and phase picking. A model can perform these tasks well without learning a time evolution operator. [4] [5]')
para('<b>Seismic forecasting.</b> GenWaveCastNet generates long sequences in latent space with flow matching. It conditions a 100 s forecast on 15.6 s of observations. Our forward problem begins before any wavefield is observed. An initial-record method belongs in a separate comparison. [6]')
title('Why the distinction matters')
para('I-JEPA predicts hidden image regions. V-JEPA 2 learns from video and adds action conditioning for planning. Both motivate predictive representations. A seismologist needs the arrival polarity, absolute time and amplitude that a representation optimized for recognition might discard. The test must score the decoded wavefield. [1] [2]')
para('Search through 21 December 2026 used web and arXiv full-text discovery, journal pages, conference programs and author materials. Queries crossed JEPA, joint embedding, Seis-JEPA and PDE-JEPA with seismic, wavefield, forward modeling, anisotropy, acoustics and latent dynamics. Operator and reduced-model searches supplied non-JEPA controls. This is a targeted narrative review, with abbreviated source labels and evidence limits on pp. 10–12.','note')
end()

start('Closest wave experiment','PDE-JEPA changed the dynamics as well')
para('Tan and colleagues give the strongest reason to continue. Their Wave-2D experiment also shows why changing the training objective alone may yield little. [7]','lead')
title('How much did each addition help?')
text(L,y+9,'Mean full-trajectory relative L2 error on Wave-2D, in percent',9.6,gray,True)
y+=20
for i,label in enumerate(['In distribution','Unseen parameters']):
    x=L+171+i*178
    rect(x,y+1,9,9,[blue,teal][i])
    text(x+15,y+9,label,9.1,ink,True)
y+=19
for label,u,v in [('Vanilla JEPA',36.3,50.2),('+ trajectory alignment',14.3,32.1),('+ structured predictor',11.4,15.7)]:
    text(L,y+16,label,10.1,navy,True)
    for j,value in enumerate([u,v]):
        rect(L+171,y+j*13,301,9,mist)
        rect(L+171,y+j*13,301*value/55,9,[blue,teal][j])
        text(R,y+8+j*13,f'{value:.1f}%',9.5,[blue,teal][j],True,'r')
    y+=34
para('Redrawn from Table 2 and Eq. 18. Lower is better. The reported mean is over per-trajectory ratios. In Table 1, Zebra scores 20.7% in distribution and beats vanilla JEPA. The full system scores 11.4%.','note')
title('What to take from the design')
para('<b>Align motion.</b> A small residual map makes the directions of change in representation space resemble those of the physical fields. An anchor keeps the map close to its starting representation. Removing that anchor improved the turning-angle metric from 10.1° to 7.6° yet worsened unseen-parameter error from 32.1% to 35.4% in the geometry ablation. Good geometry alone can mislead. [7]')
para('<b>Condition the transition.</b> Separate shared dynamics from speed-squared and damping responses. The authors integrate a learned latent vector field and fit a spatial decoder to predicted trajectories. Their four RK4 substeps require 16 vector-field evaluations per interval. An accuracy gain need not save time.')
para('For context, the manuscript reports roughly 9,000 GPU hours across the study. Our previous token experiment used nine training trajectories across six media. The number of sampled patches does not count distinct Earth models. [7]','note')
title('The limits of the analogy')
para('The experiment uses 12,000 training trajectories of a damped scalar wave on a 64 × 64 grid. Each trajectory stores displacement and its time derivative for 30 frames. Speed and damping are global. The 120 out-of-distribution trajectories used for the parameter-response analysis reuse initial conditions. These tests do not cover heterogeneous elastic scattering or a new tensor source. [7]')
para('<b>Decisive question.</b> In a separate vorticity test, alignment changed JEPA error from 8.6% to 4.0%, while the reconstruction-based LNS model went from 5.9% to 6.2% (Table 35). Test this interaction in elasticity with matched training and a shared predictor.','key')
end()


start('Repository audit','Can the tokens keep up with the wave?')
para('A local change moves only as far as the graph allows. Tesán and colleagues show how this limits wave prediction at fixed parameter count. PIC²O-Sim uses wave speed to set spatial reach for electromagnetic waves. [8] [9]','lead')
title('A bound from the implemented update')
para('The archived model groups two samples on each axis, spaced 64 m apart. Its 26 neighboring blocks are read simultaneously once per 40 ms. After n updates a localized state perturbation can move at most n blocks along any axis. The previous-frame input is local. A diagonal edge advances at most one block along each axis.')
rect(L,y,W,57,mint)
for x,name,value in [(L+12,'ONE EXCHANGE','128 m / 40 ms = 3.2 km/s'),(L+278,'TWO SEQUENTIAL EXCHANGES','256 m / 40 ms = 6.4 km/s')]:
    text(x,y+18,name,8.8,teal,True)
    text(x,y+40,value,14.3,navy,True)
y+=67
title('How often is the axial P speed above 3.2 km/s?')
data=[]
for r in rows:
    data.append([r['case'], f"{r['max_vertical_m_per_s']/1000:.3f}",f"{r['max_horizontal_m_per_s']/1000:.3f}", f"{r['vertical_pct']:.1f}%", f"{r['horizontal_pct']:.1f}%"])
table([60,101,114,111,134],['Model','Max vertical','Max horizontal','Above, vertical','Above, horizontal'],data,h=18)
para('Maxima in km/s. Percentages count the 737,280 unpadded cells in each model, with equal cell weights. For vertical transverse isotropy (VTI), vertical P speed is Vp0 and horizontal P speed is Vp0 × sqrt(1 + 2 epsilon). The code uses the actual lithology in each cell. [10]','note')
para('In the fastest horizontal material a P wave travels about 212 m during one update. A one-neighbor dependency reaches 128 m. A second exchange must consume the first exchange’s output to extend that reach. Adding more channels to the original update leaves it unchanged.')
para('<b>Interpretation.</b> This is a bound on the spread of local information. The smoothed source has spatial tails, the field includes slower modes and the cell counts are not ray or energy fractions. The audit cannot apportion the observed error. It does not diagnose instability in the reference solver.','risk')
para('The next check should use compact perturbations and group arrivals in several directions. Two exchanges clear the axial test here. Accuracy, anisotropic group propagation, numerical dispersion and stability require separate tests.','note')
end()

start('Time and phase','Which parts of a wave should JEPA predict?')
para('At a single instant, the same displacement pattern can belong to waves moving in opposite directions. A useful state must retain both the field and enough information about its motion to distinguish them.','lead')
title('Preserve phase in the interior')
para('PhaseJEPA represents oscillatory components as pairs that rotate. On synthetic multitone signals it compared phase-only and damped predictors with the same training procedure. The advantage grew beyond the training horizon. The decoded signal comparison is more useful here than the larger gain reported in latent space. [11]')
table([230,94,96,100],['Predictor','32 steps','160 steps','320 steps'],[
    ['Phase rotation','0.0217','0.0435','0.0418'],
    ['Damped rotation','0.0232','0.0806','0.1111'],
    ['Ridge fitted for each horizon','0.0059','0.0057','0.0062']],1,(1,),19)
para('PhaseJEPA Table S3. Relative signal MSE, three-seed means. The common training range ends at 32. The ridge row receives extra horizon-specific supervision. This is a different metric from the seismic relative L2 error.','note')
para('For our open model, a rigid rotation of the whole state would retain energy that should leave the domain. Test coupled oscillatory channels for interior transport, explicit load injection and separate outgoing channels. Compare against a supervised update with the identical phase constraint. A gain shared by both comes from the constraint.')
title('Train on the states that inference actually visits')
para('Semigroup-JEPA trains through recursive predictions, with an initial history of 20 frames and five training steps in its default setup. On the 2D square task the encoder trained with a GRU retained an approximately 12% advantage over the Transformer-trained encoder when either fresh predictor was fitted. This distinguishes what an encoder learned from its compatibility with one predictor. [12]')
para('Our previous refit mixed short predicted contexts into regression while keeping the encoder fixed. It could not test whether gradients from accumulated phase errors would change the representation. Use training windows of increasing duration and check complete source-driven rollouts from rest at every selection point.')
para('Measure phase independently. In PDE-JEPA’s separate advection test, adding tangent supervision lowered field error from 0.0769 to 0.0737 while the phase error measure rose from 1.15 to 1.64. A single aggregate score would have missed the trade-off. [7]')
para('<b>Protect polarity.</b> IQ-JEPA exploits relative phase in ultrasound to infer tissue properties. A seismic forward model must preserve absolute timing and the sign of every component. Reverse the applied force and require the entire predicted wavefield to reverse. [13]','key')
end()

start('Transfer evidence','Where predictive representations have helped')
para('The most promising roles for JEPA are learning which state changes matter and reducing the simulation data needed for transfer. Either benefit must appear in the predicted waveforms.','lead')
title('Use additional physical variables during training')
para('Qu et al. report shear-flow parameter MSE of 0.38 for JEPA and 0.67 for VideoMAE. A dedicated dynamics model, DISCO, reached 0.13. These are probes of what the encoder knows. They do not test a freely evolving field. [14]')
para('XP-JEPA uses physical and visual trajectories together during training. With a fresh predictor the authors report drift falling from 0.361 to 0.104. A comparable seismic test would teach a student to predict embeddings of particle velocity and stress. Give direct-regression controls the same targets. Additional labels and a JEPA objective are two distinct interventions. [15]')
title('Reuse geology across shots')
para('AeroJEPA encodes aircraft geometry and queries a spatial field. On the complete HiLiftAeroML boundary layer, pressure error matched GeoTransolver at 0.0048 in relative L2. Inference took 43 versus 187 seconds, while one velocity component was worse, 0.2749 versus 0.2489. Its separate matched early training comparison improved token retrieval from 4% to 92%. Neither comparison isolates a wave propagation speedup. [16]')
para('D-JEPA separates reusable geometry features from operating conditions. EO-JEPA evolves a land-surface state with weather as external forcing and reports a 4.4-point improvement on the 700-day EarthNet track. In our setting, cache material features once and inject the known source at each step. Never cache a simulated response for a new Earth. [17] [18]')
title('Keep transfer claims testable')
para('RD-JEPA adapts with one, five or ten trajectories from a new reaction–diffusion system. This is useful evidence about sample efficiency. Our primary test allows zero trajectories from the new medium. Measure data efficiency by changing the number of training Earth models only. [19]')
para('The most useful scaling curve would put the number of independent training media on the horizontal axis and blind receiver and volume errors on the vertical axis. Include the cost of every unlabeled trajectory. A simulation still costs compute when its annotations are hidden.','note')
para('<b>Reasons for caution.</b> Modgil’s fluid study missed its prespecified physical-organization test. Feng et al. found that pretraining gains depended on the backbone. A gated predictive autoencoder matched or beat JEPA in a controlled linear system. Include static, random and reconstruction controls and score a physical intervention. [20] [21] [22]','risk')
end()


start('Competitive alternatives','What a credible comparison must include')
para('A faster receiver trace, a lower error at one frequency and a more accurate 3D time history answer different questions. The following studies set design and measurement standards for the comparison.','lead')
title('Reduced models and learned propagation')
para('<b>Conventional reduction.</b> Hawkins et al. report roughly 1,000 times fewer unknowns for a 2D Groningen model, using a band-limited reduced basis for seismograms. A dimension reduction factor is different from wall-clock acceleration. A POD encoder followed by our own learned update also leaves out the dynamics of a complete reduced model. [23]')
para('<b>Koopman operator.</b> Bi et al. report 7.671% RMSE versus 13.88% for a comparably sized Fourier neural operator (FNO) on a 2D acoustic source test. They use six early wavefields to predict 28 later ones. The test depth of 600 m lies between 500 and 700 m. Adapt the operator to a known force from rest or score its observation-assisted version separately. [24]')
title('3D elastic comparators')
para('<b>Source-conditioned operator.</b> MIFNO trained on 27,000 simulations and predicted three-component velocity on a 32 × 32 surface grid. At the same score threshold above 8, 80.2% of predictions had excellent phase fit but only 27.8% had excellent envelope fit. Its source branch and separate phase and amplitude scores are worth borrowing. [25]')
para('<b>Full-volume frequency prediction.</b> Zou et al. report mixed frequency-domain relative losses of 0.176 on random models and 0.238 on overthrust models. Their 3D Helmholtz network uses about 1.45 billion parameters. Kong et al. reduced mean relative L2 loss by about a third with a second residual stage and increased correlation from 0.89 to 0.96 on 100 tests. Give direct supervision this same residual-training option. [26] [27]')
para('<b>Multiple shots.</b> A reciprocity-enforced operator supports repeated source queries. Compare with it for receiver work. In elastic tests exchange both position and force/receiver component, with matched source and receiver kernels. A double couple does not obey a naive scalar swap. [28]')
para('For our timing comparison, the learned volume took 0.133 s. The structured JEPA and waveform models took 2.377 and 2.361 s and both also returned receiver traces. The paired median accuracy gain was 0.008% for JEPA with three wins in six. Neither forecast quality nor workload was matched across the two architectures.','note')
para('<b>Speed must be measured at matched output.</b> Voytan and Li timed untrained tensorized FNOs against GPU finite differences. At equal spatial grid their networks were 1.4 to 80 times slower across configurations. Boundary-only output changed the economics. The study measures computational cost without testing accuracy. [29]','risk')
end()

start('Proposed architecture','A testable design for elastic waves')
para('<b>Hypothesis.</b> A learned state that preserves phase and connects neighboring rock volumes fast enough will transfer better to new shots. Predicting future embeddings may further improve weak scattered arrivals when independent training simulations are scarce.','key')
title('1    Separate the Earth from the excitation')
para('Encode the spatial density and the five independent VTI stiffnesses once per medium. Preserve thin interfaces through overlapping spatial filters and explicit contrast features across block faces. Predict local coupling matrices from both sides of each interface. A separate linear map injects the applied force or symmetric moment distribution at the correct time and location. [9] [17] [25]')
para('The old disjoint linear readout needs at least 15 features per block to have a chance of beating 2.257% error. Even a per-shot optimal rank-ten basis leaves a 5.34% lower bound. With an overlapping readout, measure the floor anew.','note')
title('2    Advance coupled pairs in latent space')
para('Represent a local oscillation with two coordinates, analogous to displacement and momentum. Mix pairs across adjacent blocks in alternating groups. Use a learned near-lossless interior map, including cross-component coupling, and distinct outgoing channels at the sides and base. Retain the free upper surface. Test a passive reduced operator as a competitor. [11] [30]')
rect(L,y,W,53,mist)
text(L+13,y+21,'z(0) = 0       z(n+1) = A(g) z(n) + B(g) s(n)       u(n) = D(g) z(n)',12.4,navy,True)
text(L+13,y+41,'g is cached geology. s is the known source. z contains all memory. D reads the requested output.',9.4,gray)
y+=61
para('For a fixed medium, keep A, B and D linear in the wave state and load. Their coefficients can be nonlinear functions of geology. This guarantees source superposition. Use two sequential spatial passes per 40 ms as a starting point. A learned transport block must not call a coarse solver or feed decoded physical fields back into the update.')
para('Constrain free interior evolution in a positive energy metric that depends on the material. Track input work and energy escaping the domain. Orthogonality in an arbitrary feature norm alone says little about physical energy. Check for checkerboard isolation and directional bias in any block partition.')
title('3    Make the latent objective earn its place')
para('During training, mask future spatial regions and predict their teacher embeddings at several lead times. Keep a signed waveform loss in every main arm. Test a residual alignment map that matches the direction and relative size of successive state changes and remains anchored to the learned codes. Train the same overlapping readout on free predictions in every arm. [7] [12]')
para('If stress and velocity must be newly exported, count their storage, simulation and processing costs. The archived displacement snapshots alone do not supply exact stresses. Start with a causal displacement history and compare any richer teacher with direct supervision using identical information.','note')
end()

start('Proposed study','How to establish what JEPA contributes')
para('Freeze this sequence before seeing test outcomes. The old X, Y and Z models are now development evidence. Any confirmatory claim needs untouched geological families.','lead')
title('A. Verify the common model before comparing losses')
para('Test a localized perturbation, a homogeneous medium and a single VTI interface. Compare one, two and three sequential exchanges at equal parameter count. Include a same-compute local mixing control. Check directional P and split S arrivals, reflection polarity, conversion amplitudes, boundary return and stability. Run an independent held-out compression test before forecasting. The Well offers 2,000 acoustic trajectories for optional screening. [32]')
title('B. Isolate the training objective')
table([185,161,174],['Training objective','No alignment','Anchored alignment'],[
    ['Signed waveforms only','A   Basic supervised','B   Geometry only'],
    ['Waveforms + JEPA','C   Predictive target','D   Both changes']],3,(2,),21)
para('Compare C with A and D with B. The difference between those gains tests the interaction suggested by PDE-JEPA. Cross-check with an equally sized direct-future head, reconstruction pretraining, POD, random or shuffled targets and a fresh-predictor swap. Match training trajectories, waveform supervision, tuning trials and training compute. Report each seed. [7] [12]')
title('C. Separate kinds of transfer')
para('Hold out geology, location, mechanism and spectral band individually, then jointly. Distinguish a new peak inside the old band from true extrapolation. Check grid convergence at the highest tested frequency. Pair the same source across a buried lens change. Compare the difference traces with the reference for timing, sign, magnitude and late energy. [31]')
para('Use the same three-component volume, receiver times and coordinates for every entry. Score full and late relative L2, bandwise phase and amplitude, component polarity and arrival lag. Hold sources together when resampling independent geological models. Use a pilot to size the sealed test and disclose family-level results.')
title('D. Decide and report separately')
para('<b>Proposed JEPA claim.</b> Retain the project’s 5% median paired relative improvement criterion against the matched supervised arm. Require support across families and seeds, a positive lower confidence bound and no worse median late or receiver errors. If only data efficiency improves, report that narrower result.','key')
para('A computational claim also requires a faster route at equal accuracy against optimized finite differences, reduced models and learned operators. Report cold setup, cached shots, output decoding, memory and training cost. Using JEPA with unchanged inference operations confers no automatic timing advantage.','note')
end()


for j,(section,note) in enumerate([
        ('Seismic precedent and wave dynamics','This list uses short titles. Click a title or a numbered citation to open the paper, program, dataset or publisher record. Manuscripts and preprints are distinguished from verified journal records.'),
        ('JEPA transfer studies and critical tests','These studies investigate related mechanisms. Their task-specific measurements provide design guidance. Published metrics are quoted from the indicated sections or abstract and were not independently replicated.'),
        ('Conventional and learned alternatives','I excluded the withdrawn operator-splitting study [33] from the evidence for effectiveness. The dataset [32] describes a possible screening test. Neither record counts as proof of a seismic JEPA gain.')]):
    start(f'Source guide   /   {j+1} of 3',section,21)
    para(note,'note',12)
    for s in sources[11*j:11*j+11]:
        num=int(s['id'])
        label=s['short_title']
        a=s['authors']
        c=red if num==33 else teal
        text(L,y+10,f'{num:02d}',10,c,True)
        text(L+27,y+10,label,10.2,navy,True)
        url(y-3,L+24,R,17,s['url'])
        ref=s['identifier']
        ref=('Web record' if ref.startswith('http') else 'DOI '+ref if ref.startswith('10.') else 'arXiv '+ref)
        met=a+'    /    '+s['publication_or_record']
        assert C.stringWidth(met+ref,'Helvetica',9.2)<W-44
        text(L+27,y+23,met,9.2,gray)
        text(R,y+23,ref,9.2,c,False,'r')
        text(L+27,y+36,s['scope'],9.1,ink)
        rule(y+44)
        y+=50
    if j==0:
        link('Seis-JEPA project description • supplementary pointer for record 03', 'https://github.com/Dr-WaleedFakhr/Seismic-JEPA-paper')
        link('Seismic JEPA • previous study and results at the reviewed revision',repo+'wave/README.md')
    elif j==1:
        link('Previous study • latent predictor and neighborhood definition',repo+'wave/tokens.py')
        link('Previous study • error decomposition and compression bounds',repo+'wave/results/tokens/projection.json')
    else:
        link('Previous study • six geology and source designs',repo+'wave/BLIND.md')
        link('Previous study • original comparison criteria',repo+'wave/PROTOCOL.md')
    end()
assert used == set(range(1,34)), used
C.save()
