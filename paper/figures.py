"""Draw paper panels from signed, unscaled displacement and tabulated measures."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper' / 'figures'
W = 6.4 * 72
INK, MUTE, LINE = '#123348', '#425F70', '#C8D5DA'
TEAL, RUST, NAVY = '#00796B', '#B64D23', '#1A436B'



class Figure:
    """Coordinates in points measured from the top left of the media box."""
    def __init__(self, stem, height, title):
        self.h = height
        self.path = OUT / f'{stem}.pdf'
        self.c = Canvas(str(self.path), pagesize=(W, height), invariant=1)
        self.c.setTitle(title)
        self.c.setAuthor('Seismic JEPA research project')

    def text(self, x, y, label, align='left', size=8.5, color=INK, bold=False):
        font = 'Helvetica-Bold' if bold else 'Helvetica'
        width = self.c.stringWidth(label, font, size)
        x -= width * dict(left=0, center=.5, right=1)[align]
        assert 0 <= x <= W-width and size*.7 <= y <= self.h-size*.2, label
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(x, self.h-y, label)

    def vertical(self, x, y, label):
        self.c.saveState()
        self.c.setFillColor(HexColor(INK))
        self.c.setFont('Helvetica-Bold', 8.5)
        self.c.translate(x, self.h-y)
        self.c.rotate(90)
        self.c.drawCentredString(0, 0, label)
        self.c.restoreState()

    def line(self, x1, y1, x2, y2, color=LINE, width=.5):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x1, self.h-y1, x2, self.h-y2)

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, self.h-y-h, w, h, fill=1, stroke=0)

    def dot(self, x, y, color, radius=2.5):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, self.h-y, radius, fill=1, stroke=0)

    def image(self, x, y, w, h, data):
        # Interpolate the signed scalar values for display, then map to RGB.
        # The low-amplitude neutral color and both extrema are shared by all panels.
        assert np.isfinite(data).all() and np.max(np.abs(data)) <= 1.00001
        scalar = Image.fromarray(data.astype('f')).resize(
            (round(5*w), round(5*h)), Image.Resampling.BILINEAR)
        u = np.asarray(scalar)
        rgb = np.where((u < 0)[..., None], [22, 74, 133], [178, 56, 23])
        a = np.abs(u)[..., None]
        pic = Image.fromarray(np.rint((1-a)*[250, 250, 249]+a*rgb).astype('uint8'))
        self.c.drawImage(ImageReader(pic), x, self.h-y-h, width=w, height=h)

    def close(self):
        self.c.showPage()
        self.c.save()
        print(f'{self.path.name}  {W:.1f} x {self.h:g} pt')


import csv
import argparse
from paper.atlas import block, C, image, face
from geology import roster
from benchmark.score import TEST,ROSTER

def grid():
    f=Figure('grids',278,'Eight 3D geological models through the source')
    for j,k in enumerate(['B1','X01','X06','X09','W1','F2','G3','G7']):
        x=2+(j%4)*116
        y=95+117*(j//4)
        block(f.c,x,f.h-y,82,k)
        f.text(x,y+13,k+'   '+roster.family(k),size=8.5,bold=True)
    for j,name in enumerate(['Shallow rock','Marine shale','Channel sand','Siltstone','Seal shale','Reservoir sand','Limestone','Lower shale','Basal unit','Salt']):
        x=2+j%5*92;y=247+j//5*16
        f.rect(x,y-6,10,8,C[j])
        f.text(x+14,y+1,name,size=8.1)
    f.close()

def extract():
    data={}
    for k in ['X05','G3','F2','N1']:
        with np.load(roster.WORK/k/'ui.npz') as f:
            for name in ['section','line','vol_ss','line_ss']:
                data[k+'_'+name]=f[name]
    np.savez_compressed(ROOT/'paper/sections.npz',**data)

def signed(f,a,b,xs,y,w,h):
    scale=max(np.max(abs(t)) for t in (a,b,b-a))
    for i,u in enumerate((a,b,b-a)):
        f.image(xs[i],y,w,h,u/scale)
    return scale

def bar(f,y):
    f.text(35,y,'Signed vertical displacement',size=8,color=MUTE)
    f.text(284,y,'Negative',size=8,color='#164a85')
    f.image(322,y-8,76,9,np.linspace(-1,1,150)[None])
    f.text(404,y,'Positive',size=8,color='#b23817')

def waves():
    with np.load(ROOT/'paper/sections.npz') as data:
        xs=[36,179,322]
        for gather,k in [(False,'X05'),(True,'N1')]:
            f=Figure('gathers' if gather else 'slices',377 if gather else 404,'Signed vertical displacement in layered media')
            for x,l in zip(xs,['Finite differences','Recurrent JEPA','JEPA minus FD']):
                f.text(x+67,10,l,'center',9.5,TEAL,True)
            if gather:
                for j,key in enumerate(['N1','G3','F2']):
                    d=data[key+'_line']
                    top=22+j*116
                    scale=signed(f,*d,xs,top,134,91)
                    f.vertical(8,top+45,key+'   /   time (s)')
                    for x in xs:
                        f.text(x,top+101,'0',size=7)
                        f.text(x+134,top+101,'3.04 km','right',size=7)
                    for t in (0,.8,1.6):
                        y=top+91*(t+.79)/2.8
                        f.text(31,y+2,f'{t:g}','right',size=7)
                        f.line(33,y,36,y,MUTE)
                    f.text(246,top+101,'limit  ±'+format(scale,'.2g'),'center',7,MUTE)
                bar(f,371)
            else:
                for j,t in enumerate([29,39,59]):
                    a,b=data[k+'_section'][:,t]
                    y=22+123*j
                    scl=signed(f,a,b,xs,y,134,109)
                    f.vertical(11,y+53,f'{(t-19)*.04:.2f} s')
                    for i in (0,1,2):
                        f.text(31,y+109*i/2+2,('64','1280','2496')[i],'right',size=7)
                    f.text(36,y+118,'0',size=7)
                    f.text(170,y+118,'3,008 m','right',size=7)
                    f.text(245,y+118,'limit  ±'+format(scl,'.3g'),'center',7,MUTE)
                bar(f,399)
            f.close()

def csvread(name):
    with (ROOT/'results'/(name+'.csv')).open() as fh:return list(csv.DictReader(fh))

def drift():
    rows=csvread('drift')
    f=Figure('drift',185,'Time-resolved 3D error after the force peak')
    for j,kind in enumerate(('VTI','ISO')):
        left=28+231*j
        f.text(left,10,kind+'   /   relative error (%)',bold=True,size=9)
        x=lambda i:left+i*31.8
        y=lambda v:135-v*1.05
        for v in range(0,101,25):
            f.line(left,y(v),x(6),y(v));f.text(left-6,y(v)+2,str(v),'right',7.8,MUTE)
        for i in range(7):f.text(x(i),149,f'{(i-1)*.4:g}','center',8)
        for a,c in [('isolated',MUTE),('jepa',TEAL),('direct',RUST)]:
            vals=[float(r['vol_pct']) for r in rows if r['arm']==a and r['medium']==kind]
            assert len(vals)==7
            for i in range(7):
                if i:f.line(x(i-1),y(vals[i-1]),x(i),y(vals[i]),c,1.4)
                if a=='direct':f.rect(x(i)-1.8,y(vals[i])-1.8,3.6,3.6,c)
                else:f.dot(x(i),y(vals[i]),c,2.7 if a=='jepa' else 1.8)
    f.text(0,178,'End of 0.4 s interval (s)',size=8.7,bold=True)
    for x0,c,name in [(174,TEAL,'JEPA'),(248,RUST,'Direct'),(324,MUTE,'Refit without messages')]:
        f.line(x0,175,x0+13,175,c,2);f.text(x0+18,178,name,size=8.5,color=c)
    f.close()

def paired():
    rows=csvread('shots')
    small={a['case']+'_'+a['arm']:a for a in rows if a['role']=='test'}
    ks=sorted((k for k in TEST if k[-1]!='i'),key=lambda k:float(small[k+'_jepa']['volume']))
    f=Figure('paired',190,'Effects of removing the moving teacher on each shot')
    for j,key in enumerate(('volume','late_volume')):
        vals=np.array([[100*(1-float(small[k+i+'_jepa'][key])/float(small[k+i+'_direct'][key])) for k in ks] for i in ('','i')])
        left=28+231*j
        f.text(left,11,('Full record' if not j else 'Late window')+'    /    paired gain (%)',bold=True,size=9)
        step=max(1,int(np.ceil(abs(vals).max()/2)))
        x=lambda i:left+i*3.94
        y=lambda v:81-v*26/step
        for m in (-2,-1,0,1,2):
            v=step*m
            f.line(left,y(v),x(48),y(v),MUTE if not m else LINE,.9 if not m else .5)
            f.text(left-4,y(v)+2.5,str(v),'right',7.7)
        for i,(a,b) in enumerate(vals.T):
            f.line(x(i),y(a),x(i),y(b))
            f.dot(x(i),y(a),TEAL,1.85);f.dot(x(i),y(b),RUST,1.35)
        for i in (0,12,24,36,48):f.text(x(i),149,str(i+1),'center',7.8)
    f.text(0,175,'Shot rank by full VTI error',bold=True)
    f.dot(162,172,TEAL);f.text(170,175,'VTI',color=TEAL)
    f.dot(214,172,RUST);f.text(222,175,'Isotropic',color=RUST)
    f.text(457,175,'Positive favors JEPA','right',8.6,MUTE)
    f.close()

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--extract',action='store_true')
    cli.add_argument('--fields-only',action='store_true')
    args=cli.parse_args()
    if args.extract:extract()
    grid();waves()
    if not args.fields_only:drift();paired()
