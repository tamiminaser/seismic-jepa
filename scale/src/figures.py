"""Rebuild the paper graphics and numerical tables from the committed measurements."""
from earth import ROOT, ROCK, SHOTS, earth
from pathlib import Path
import numpy as np
import json,sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from PIL import Image,ImageColor

out=ROOT.parent/'figures'
out.mkdir(exist_ok=True)
res=ROOT/'results'
ink='#122e44';teal='#007568';blue='#2c6093';rust='#be522d';grey='#4b6379';line='#cad9df'
palette=['#bccabf','#5f97b5','#51ccba','#cead7c','#386a91','#f49253','#b7adcb','#627095','#344b64','#f4f8fd']
colors=np.array([ImageColor.getrgb(p) for p in palette],dtype='u1')
def start(name,height):
    global c
    c=Canvas(str(out/(name+'.pdf')),pagesize=(600,height),invariant=1)
    c.setTitle('Seismic JEPA | '+name)
def text(x,y,s,size=12,col=ink,bold=False,align='left'):
    c.setFillColor(HexColor(col))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    {'left':c.drawString,'mid':c.drawCentredString,'right':c.drawRightString}[align](x,y,str(s))
def rule(x,y,u,v,col=line,lw=.7):
    c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.line(x,y,u,v)
def raster(x,y,w,h,rgb):
    pic=Image.fromarray(rgb).resize((rgb.shape[1]*6,rgb.shape[0]*6),Image.Resampling.NEAREST)
    c.drawImage(ImageReader(pic),x,y,w,h)
    c.setStrokeColor(HexColor('#8ea6b8'));c.setLineWidth(.6);c.rect(x,y,w,h)
def geology():
    a=earth(SHOTS['R1'])
    for name in ('sectors','map'):
        start(name,267 if name=='sectors' else 234)
        if name=='sectors':
            sets=[earth(SHOTS[k])[:,48] for k in ['R1','R2','R3']]
            titles=['R1   Salt and faults','R2   Faulted layers','R3   Folded layers']
            h=150;y=82
        else:
            sets=[a[z] for z in [15,32,50]]
            titles=['480 m    Channel','1,024 m    Salt flank','1,600 m    Deep beds']
            h=180;y=23
        for i,(arr,t) in enumerate(zip(sets,titles)):
            x=33+192*i
            raster(x,y,180,h,colors[arr])
            text(x,y+h+10,t,12,ink,True)
            for u in [0,1,2,3]:
                fx=x+u*180/3.072
                rule(fx,y-3,fx,y,grey)
                text(fx,y-15,str(u),10,grey,align='mid')
            if not i:
                for z in range(3 if name=='sectors' else 4):
                    fy=y+h-180*z/3.072
                    text(x-7,fy-3,z,10,grey,align='right')
                    rule(x-3,fy,x,fy,grey)
                text(0,y+h-4,'km',9,grey)
        if name=='sectors':
            for j,(p,rock) in enumerate(zip(palette,ROCK)):
                x=2+119*(j%5);fy=33-23*(j//5)
                c.setStrokeColor(HexColor('#8192a1'));c.setFillColor(HexColor(p))
                c.rect(x,fy-1,11,11,fill=1)
                text(x+16,fy,rock[0],10.5)
        else:
            c.setDash([3,2]);c.setStrokeColor(HexColor(ink));c.setLineWidth(1.5)
            c.rect(33+180*864/3072,y+180*(1-2528/3072),22.5,22.5)
        c.save()
    img=np.hstack([colors[earth(SHOTS[k])[:,48]] for k in ['R1','R2','R3']])
    img[:,[95,96,191,192]]=255
    Image.fromarray(img).resize((1440,400),Image.Resampling.NEAREST).save(out/'sectors.png')
def heat(a,s):
    v=np.clip(a/s,-1,1)[:,:,None]
    return (np.array([249,248,243])+np.maximum(v,0)*[-66,-201,-225]+np.maximum(-v,0)*[-233,-178,-119]).astype('u1')
def gathers(name,measurements):
    start(name,215*len(measurements)+6)
    for j,(label,left,right,a,b,xt,yt) in enumerate(measurements):
        y=215*(len(measurements)-1-j)+27
        peak=max(np.max(abs(a)),np.max(abs(b)));delta=a-b;s=np.max(abs(delta))
        text(40,y+173,label,13,ink,True)
        text(591,y+173,'Relative difference   %.2f%%'%(100*np.linalg.norm(delta)/np.linalg.norm(b)),12,teal,True,'right')
        for i,(field,norm,t) in enumerate([(a,peak,left),(b,peak,right),(delta,s,'Difference  x %.1f'%(peak/s))]):
            x=40+189*i
            text(x,y+150,t,11,grey,True)
            raster(x,y,170,141,heat(field,norm))
            for f,txt in xt:
                text(x+f*170,y-14,txt,10,grey,align='right' if f>.90 else 'mid')
            if i==0:
                for f,txt in yt:
                    text(x-5,y+141*(1-f)-3,txt,10,grey,align='right')
    c.save()
def patch():
    data=np.load(res/'patch.npz')
    gathers('local',[(str(f)+' Hz   /   Vertical displacement','8 m control','4 m target',data[f'coarse{f}'],data[f'fine{f}'],
                    [(.5/48,'0'),(24.5/48,'192'),(47.5/48,'376 m')],[((k+.5)/61,'0 ms' if k==0 else str(k*5)) for k in range(0,61,20)]) for f in (12,16)])
def sector():
    a,b,l,_=np.load(res/'grid.npz')['line']
    xt=[(.5/96,'0'),(48.5/96,'1.54'),(95.5/96,'3.04 km')]
    yt=[(.5/30,'0.84 s'),(9.5/30,'1.20'),(19.5/30,'1.60'),(29.5/30,'2.00')]
    gathers('grid',[('R1   /   Full-sector grid test','32 m reference','16 m reference',a,b,xt,yt),
                    ('R1   /   Forecast on the training grid','Learned with detail','32 m reference',l,a,xt,yt)])
def rollout(scores):
    start('rollout',235)
    top = max(max(s['curve']) for key in ('R1','R7') for s in scores[key].values())
    # Use one scale for both shots, with ticks at multiples of 0.1 percentage point.
    tick = np.ceil(1.04*top*1000/4)/10
    for i,k in enumerate(['R1','R7']):
        x=41+298*i
        text(x,210,{'R1':'R1   Vertical force, 1.6 Hz','R7':'R7   Radial force, 1.8 Hz'}[k],13,ink,True)
        for j in range(5):
            y=52+35*j
            rule(x,y,x+246,y)
            text(x-7,y-3,'%.1f'%(j*tick)+('%' if j==4 else ''),11,grey,align='right')
        for n in [0,9,19,29]:
            text(x+n*246/29,36,'%0.2f'%(.84+.04*n)+(' s' if n==29 else ''),11,grey,align='right' if n==29 else 'mid')
        for j,(label,col,caption) in enumerate([('zero',grey,'None'),('fixed',blue,'Fixed'),('learned',teal,'Fitted'),
                                     ('fixed_detail',blue,'Fixed + detail'),('learned_detail',teal,'Fitted + detail')]):
            if j in [1,3]:c.setDash([4,2])
            y=52+np.array(scores[k][label]['curve'])*(3500/tick)
            assert y.max()<193
            for l in range(29):
                rule(x+l*246/29,y[l],x+(l+1)*246/29,y[l+1],col,1.8 if j<3 else 2.9)
            if i==0:
                z=[8,107,207,305,450][j]
                rule(z,12,z+28,12,col,1.8 if j<3 else 2.9)
                text(z+33,8,caption,11,ink)
            c.setDash([])
    c.save()

def tables(scores):
    grid=json.loads((res/'grid.json').read_text())
    fit=json.loads((res/'fit.json').read_text())
    def save(name,rows):
        (res/(name+'.tex')).write_text(''.join(' & '.join(row)+r' \\'+'\n' for row in rows))
    def pc(x):return '%.3f'%(100*x)
    def metric(k,m,p):return scores[k][m][p]
    names=['zero','fixed','learned','fixed_detail','learned_detail']
    E=[k for k in scores if k.startswith(('N','R'))]
    assert len(E)==12
    save('cases',[[k,*[pc(metric(k,m,'volume')) for m in names],pc(metric(k,'learned_detail','line'))] for k in E])
    save('rocks',[[row[0],*(str(x) for x in row[1:4]),*['%.2f'%x for x in row[4:]]] for row in ROCK])
    save('parameters',[[t,*['$%.5f$'%x for x in w]] for t,w in [('Displacement',fit['weights'][:4]),('Difference',fit['weights'][4:])]])
    save('comparison',[[caption,pc(d['base_fine']),pc(d['learned_base']),pc(d['learned_fine']),'%.5f'%d['correlation']]
                       for caption,d in zip(['Volume subset','Receiver line'],[grid['volume'],grid['line']])])
    med=lambda keys,p,m:np.median([metric(k,m,p) for k in keys])
    save('groups',[[caption,*[pc(med(keys,p,m)) for m in names]] for caption,keys,p in
                   [('N1--N3 volume',E[:3],'volume'),('R1--R9 volume',E[3:],'volume'),('All 12 volumes',E,'volume'),('All 12 lines',E,'line')]])
    save('modal',[[caption,*[pc(med(keys,'latent',m)) for m in names[:3]]] for caption,keys in
                  [('N1--N3',E[:3]),('R1--R9',E[3:]),('All 12',E)]])
    def wins(a,b,p):
        return sum(metric(k,b,p)<metric(k,a,p) for k in E)
    values={'TimeVolume':pc(grid['volume']['base_halfdt']),'TimeLine':pc(grid['line']['base_halfdt']),
            'SpaceVolume':pc(grid['volume']['halfdt_fine']),'SpaceLine':pc(grid['line']['halfdt_fine']),
            'GridError':pc(grid['volume']['base_fine']),'ForecastError':pc(grid['volume']['learned_base']),
        'ForecastFine':pc(grid['volume']['learned_fine']),'GridLine':pc(grid['line']['base_fine']),
        'WinCount':wins('fixed','learned','volume'),'DetailCount':wins('fixed_detail','learned_detail','volume'),
        'LineCount':wins('fixed_detail','learned_detail','line'),'ModalCount':wins('fixed','learned','latent'),
        'ValLow':pc(min(scores[k]['learned_detail']['volume'] for k in scores if k[0]=='V')),
        'ValHigh':pc(max(scores[k]['learned_detail']['volume'] for k in scores if k[0]=='V'))}
    for i,m in enumerate(names):
        values['Median'+['Zero','Fixed','Fit','BaseDetail','FitDetail'][i]]=pc(med(E,'volume',m))
    early,mid,late=np.load(res/'grid.npz')['sums'].reshape(8,3,10).sum(axis=2).T
    for label,total in [('Early',early),('Middle',mid),('Late',late)]:
        values[label+'Spatial']='%.2f'%(100*np.sqrt(total[7]/total[4]))
    def sci(x):
        m,e = f"{x:.2e}".split('e')
        return m+r'\times 10^{'+str(int(e))+'}'
    def load(filename):
        return json.loads((res/f'{filename}.json').read_text())
    ab = load('ablations')
    domain = load('domain')['pairs']
    local = load('patch')['relative_l2']
    axis = load('axis')
    step = ab['one_step']
    paired = ab['paired']
    values.update(
        TrainZero=pc(fit['zero']), TrainFixed=pc(fit['fixed']), TrainFit=pc(fit['learned']),
        CondRaw=sci(step['condition']), CondReg=sci(step['ridge_condition']),
        RidgeValue=sci(fit['ridge']), RLinear=pc(metric('R1','learned','volume')),
        RDetail=pc(metric('R1','learned_detail','volume')),
        RLineFixed=pc(metric('R1','fixed_detail','line')), RLineFit=pc(metric('R1','learned_detail','line')),
        OuterVolume=pc(domain['outgoing_extension']['volume']),
        AxisChange='%.2f'%(100*axis['different_fraction']),
        AxisFD='%.5f'%(100*axis['fd_symmetry']), AxisFit=pc(axis['fitted_symmetry']),
        AxisAligned='%.5f'%(100*axis['aligned_symmetry']),
        AxisNative=pc(axis['metrics']['learned_detail']['volume']),
        NTwoFixed='%.4f'%(100*metric('N2','fixed','volume')),
        NTwoFit='%.4f'%(100*metric('N2','learned','volume')),
        NTwoFixedDetail=pc(metric('N2','fixed_detail','volume')),
        NTwoFitDetail=pc(metric('N2','learned_detail','volume')),
        LinearGain='%.2f'%paired['Linear volume']['median_relative_pct'],
        LineIncrease='%.2f'%(-paired['Receiver line with detail']['median_relative_pct']),
        LineFixed=pc(med(E,'line','fixed_detail')), LineFitted=pc(med(E,'line','learned_detail')),
        DetailGain='%.2f'%paired['Volume with detail']['median_relative_pct'])
    # Separate late-frame diagnostics from the energy-weighted pooled score.
    worst = max(E, key=lambda k: metric(k,'learned_detail','worst'))
    index = int(np.argmax(metric(worst,'learned_detail','curve')))
    values.update(MedianLast=pc(med(E,'last','learned_detail')), PeakShot=worst,
                  PeakTime=f'{0.84+0.04*index:.2f}', PeakError=pc(metric(worst,'learned_detail','worst')))
    for tag,freq in [('Twelve','12'),('Sixteen','16')]:
        for label,window in [('Local','full'),('Late','late')]:
            values[label+tag]='%.2f'%(100*local[freq][window])
    save('domain',[[caption,pc(domain[k]['volume']),pc(domain[k]['line'])] for caption,k in [
        ('Strip, standard vs extended','sponge_extension'),
        ('One-way, standard vs extended','outgoing_extension'),
        ('Extended strip vs extended one-way','wide_vs_wide')]])
    print(values)
    (res/'values.tex').write_text(''.join(r'\newcommand{\%s}{%s}'%(k,v)+'\n' for k,v in values.items()))
if __name__=='__main__':
    geology();patch()
    if '--geology' not in sys.argv:
        data=json.loads((res/'scores.json').read_text())
        sector();rollout(data);tables(data)
