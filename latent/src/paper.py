"""Build the companion manuscript from the audited numbers and saved panels."""
from cases import ROOT,OUT,TEST
import spatial_paper as spatial
from pathlib import Path
import json,shutil,subprocess,sys
import numpy as np
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

HERE=OUT.parent
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)
def rd(n):return json.loads((OUT/(n+'.json')).read_text())
s=rd('scores');p=rd('portable');tm=rd('timings');d=rd('diagnostics');rs=rd('ranks')
def pc(x,n=4):return f'{100*x:.{n}f}'
def save(name,rows):
    (OUT/(name+'.tex')).write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows))

vals={}
def tables():
    g=s['medians']['latent'];t=tm['median_seconds'];R=tm['accuracy']
    vals.update(Rank=s['rank'],Setup=f"{tm['setup_seconds']:.2f}",Threshold=tm['repeats_to_pay_back'],
        FitTime=f"{np.median(tm['fit_s'])*1000:.0f}",FD=f"{t['fd']:.2f}",Old=f"{t['hybrid']:.2f}",
        LatMS=f"{1000*t['latent']:.2f}",PodMS=f"{1000*t['pod_conv']:.2f}",
        GreenMS=f"{1000*t['conv']:.2f}",Coarse=f"{t['portable']:.2f}",Speed=f"{t['fd']/t['portable']:.1f}",
        Field=pc(g['volume'],3),Gather=pc(g['line'],3),LateField=pc(g['volume_late'],3),
        LateLine=pc(g['line_late'],3),Phase=f"{g['phase_rms_deg']:.4f}",
        DLine=pc(s['records']['doublet']['latent']['line']),DField=pc(s['records']['doublet']['latent']['volume']),
        FastVol=pc(p['medians']['volume_full']['fitted'],2),FastLine=pc(p['medians']['line_full']['fitted'],3))
    spatial.check()
    save('components', spatial.component_table())
    fields, peak, gain = spatial.panels()
    with np.load(spatial.ARCHIVE) as archive:
        vector = spatial.relative(archive['prediction'], archive['reference'])
        y = spatial.SHOTS['N2'][5] // 2
        plane, reference, residual = spatial.plane_stats(archive, 'N2', 'X-Z', 1)[y]
        full_z = spatial.ratio(archive['N2'][:, :, 2].sum(axis=1))
    spatial_values = dict(PlaneError=pc(plane,3), PlaneVolume=pc(full_z),
                          PlaneFactor=f'{plane/full_z:.2f}', RefRMS=pc(reference,1),
                          ResRMS=pc(residual,1), FrameZ=pc(spatial.relative(fields[1], fields[0])),
                          FrameVector=pc(vector), SurfaceThreshold=f'{spatial.LEVEL*100:g}',
                          SurfaceGain=f'{gain:,}', VolumePeak=f'{peak:.2f}')
    (OUT/'spatial_values.tex').write_text(''.join(r'\newcommand{\%s}{%s}'%(k,v)+'\n'
                                                  for k,v in spatial_values.items()))
    control=[]
    for key,title in [('fd','Direct FD'),('hybrid','Previous hybrid'),('base','Reduced, fixed'),('portable','Reduced, fitted')]:
        raw=tm['native'][key]
        a,b=['---','---'] if key=='fd' else ([pc(R[key][e]) for e in ('line','volume')] if key=='hybrid'
                    else [pc(p['cases']['R1'][e+'_full']['base' if key=='base' else 'fitted']) for e in ('line','volume')])
        control.append([title,f'{t[key]:.2f}',f'{min(raw):.2f}--{max(raw):.2f}',a,b])
    save('native',control)
    save('reuse',[[title,f"{np.median(tm['line'][key])*1000:.3f}",f'{t[key]*1000:.3f}',pc(R[key]['line'],5),
        pc(R[key]['volume'],5)] for key,title in [('conv','Pulse convolution'),('pod_conv','POD convolution'),('latent','Latent recurrence')]])
    save('dimension',[[key,*[pc(x) for x in np.max(list(v.values()),axis=0)]] for key,v in rs['grid'].items()])
    rows=[]
    for k in TEST:
        row=s['records'][k];pod=d['cases'][k]
        rows.append([k,pc(row['latent']['line']),pc(row['latent']['volume']),pc(pod['pod_line']),pc(pod['pod_volume']),
                     pc(row['conv']['line'],5),pc(row['conv']['volume'],5)])
    a,b=s['medians']['latent'],s['medians']['conv']
    save('fixed_scores',rows+[[r'\hd{Median}',pc(a['line']),pc(a['volume']),pc(d['medians']['pod_line']),
         pc(d['medians']['pod_volume']),pc(b['line'],5),pc(b['volume'],5)]])
    save('transfer',[[title,pc(x['base'],3),pc(x['fitted'],3),str(x['wins'])+'/12',pc(x['median_paired_reduction'],2)]
       for key,title in [('line_full','Receivers'),('volume_full','Volume'),('line_late','Late receivers'),('volume_late','Late volume')]
       for x in [p['medians'][key]]])
    save('gradient',[[title,pc(d['medians'][key+'_div']),pc(d['medians'][key+'_curl']),
        f"{d['medians'][key+'_median_abs_shift_ms']:.4f}"] for key,title in [('latent','Fixed geometry'),('portable','Reduced mesh')]])
    (OUT/'values.tex').write_text(''.join(r'\newcommand{\%s}{%s}'%(k,v)+'\n' for k,v in vals.items()))

def label(c,x,y,msg,color='#122e44',bold=False,sz=12,center=False):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',sz)
    (c.drawCentredString if center else c.drawString)(x,y,msg)

def plot():
    with np.load(OUT/'sections.npz') as a:
        u,v=[a['R1_'+name][34] for name in ('reference','prediction')]
    c=Canvas(str(FIG/'salt.pdf'),pagesize=(620,205),invariant=1)
    c.setTitle('R1 vertical displacement at 0.60 s')
    scale=max(np.max(abs(x)) for x in (u,v))
    e=np.max(abs(v-u))
    for j,(x,m,title) in enumerate([(u,scale,'Direct FD'),(v,scale,'Latent prediction'),(v-u,e,'Residual   x %.0f'%(scale/e))]):
        left=27+j*201;w=186;h=w*39/48
        label(c,left,184,title,bold=True,sz=13)
        q=np.clip(x/m,-1,1)[:,:,None]
        rgb=np.array([249,248,243])+np.maximum(q,0)*[-66,-201,-225]+np.maximum(-q,0)*[-233,-178,-119]
        img=Image.fromarray(rgb.astype('u1')).resize((576,468),Image.Resampling.NEAREST)
        c.drawImage(ImageReader(img),left,23,w,h)
        for i in [0,16,32,47]:
            label(c,left+(i+.5)*w/48,9,['0','1.02','2.05','3.01'][[0,16,32,47].index(i)],sz=10,center=True)
        if j==0:
            for i,y in [(0,'0.06'),(15,'1.02'),(31,'2.05'),(38,'2.50')]:
                label(c,1,20+h*(1-(i+.5)/39),y,sz=10)
    c.save()
    with np.load(OUT/'measurements.npz') as a:
        x,y=a['doublet_truth'][:,48],a['doublet_latent'][:,48]
    c=Canvas(str(FIG/'doublet.pdf'),pagesize=(620,166),invariant=1)
    c.setTitle('Independent two-pulse test, R1')
    label(c,22,149,'Vertical displacement at X = 1536 m',bold=True,sz=13)
    def draw(series,m,offset,size,col,dashed=False):
        c.setLineWidth(1.65);c.setStrokeColor(HexColor(col))
        c.setDash([4,3] if dashed else [])
        path=c.beginPath()
        for i,h in enumerate(series):
            (path.lineTo if i else path.moveTo)(22+575*i/139,offset+h*size/m)
        c.drawPath(path);c.setDash([])
    for h in (40,104):
        c.setStrokeColor(HexColor('#b5c6cc'));c.line(22,h,597,h)
    peak=max(np.abs(x));err=max(np.abs(y-x))
    draw(x,peak,104,32,'#194568');draw(y,peak,104,32,'#d55122',True)
    draw(y-x,err,40,18,'#007665')
    for i,val in enumerate(['FD','Latent (dashed)','Residual  x %.0f'%(peak/err)]):
        label(c,[318,351,477][i],149,val,['#194568','#d55122','#007665'][i],True,11)
    for i in [0,39,79,119,139]:
        label(c,22+575*i/139,5,'%.2f s'%((i-39)*.02),sz=10,center=True)
    c.save()
if __name__=='__main__':
    tables();plot();spatial.figures(FIG, label)
    if shutil.which('pdflatex'):
        tmp=ROOT/'.runs/latent/pdf'
        tmp.mkdir(parents=True,exist_ok=True)
        for _ in range(2):
            subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory='+str(tmp),
                            'Latent-Propagation.tex'],cwd=HERE,check=True,stdout=(tmp/'build.log').open('w'))
        shutil.copyfile(tmp/'Latent-Propagation.pdf',HERE/'Latent-Propagation.pdf')
    else:print('Install TeX Live for PDF rendering. Tables and figures were regenerated.')
