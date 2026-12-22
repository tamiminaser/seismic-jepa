"""Vector figure for the controlled reflection experiment, drawn from saved traces."""
from pathlib import Path
import numpy as np
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
import analyze as a

HERE = Path(__file__).resolve().parent
INK = '#18354A'
MUTE = '#435D70'
TEAL = '#007665'
ORANGE = '#B34620'
RULE = '#C8D5DA'
SHADE = '#FDF0DC'
WIDTH, HEIGHT = 460, 310


class Figure:
    def __init__(self, file):
        self.c = Canvas(str(file), pagesize=(WIDTH, HEIGHT), invariant=1)
        self.c.setTitle("Differential elastic response to a buried 640 m shift")

    def text(self,x,y,s,size=8,color=INK,bold=False,align=0):
        font = 'Helvetica-Bold' if bold else 'Helvetica'
        w = stringWidth(s,font,size)
        x -= align*w
        if x < 0 or x+w>WIDTH or y>HEIGHT-1 or y<size*.7:
            raise ValueError(f'Out of bounds {x}, {y}, {w} for {s}')
        self.c.setFont(font,size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(x,HEIGHT-y,s)

    def line(self,x1,y1,x2,y2,color=RULE,w=.55,dash=()):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(w)
        self.c.setDash(dash)
        self.c.line(x1,HEIGHT-y1,x2,HEIGHT-y2)
        self.c.setDash([])

    def rect(self,x,y,w,h,color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x,HEIGHT-y-h,w,h,fill=1,stroke=0)

    def dot(self,x,y,color,r=1.6):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x,HEIGHT-y,r,fill=1,stroke=0)

    def curve(self,x,y,color,w=1.2,dash=()):
        p=self.c.beginPath()
        p.moveTo(x[0],HEIGHT-y[0])
        for u,v in zip(x[1:],y[1:]):
            p.lineTo(u,HEIGHT-v)
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(w)
        self.c.setDash(dash)
        self.c.drawPath(p,stroke=1,fill=0)
        self.c.setDash([])


def geometry(f):
    f.text(1,10,'A    Move the top of the limestone',9,bold=True)
    xx=[39,85]
    Y=lambda z:31+z*104/2560
    for x,h,k in zip(xx,(a.H1,a.H2),('P1','P2')):
        f.text(x+18,25,k,8,bold=True,align=.5)
        for p,q,color in [(0,h,'#CBDDE7'),(h,2288,'#ECC17B'),(2288,2560,'#788F9E')]:
            f.rect(x,Y(p),36,Y(q)-Y(p),color)
        f.line(x,Y(h),x+36,Y(h),INK,.9)
        f.dot(x+18,Y(448),ORANGE,2.6)
        f.rect(x+15.5,Y(832)-2.5,5,5,TEAL)
    for z in (0,448,832,1456,2096,2560):
        f.text(33,Y(z)+2.2,f'{z:,}',7.4,MUTE,align=1)
    for z,k,c in [(448,'Force',ORANGE),(832,'Probe',TEAL),(1456,'P1 top',INK),(2096,'P2 top',INK)]:
        f.text(126,Y(z)+2.2,k,7.8,c,bold=True)
    f.text(1,150,'Depth (m)   /   Shale above and below',7.7,MUTE)


def plane(f, data):
    f.text(193,10,'B    First PP return at 960 m, horizontal mean',9,bold=True)
    X=lambda t:232+(t-.48)*207/.12
    Y=lambda v:82-v*50/.020
    for v in (-.02,-.01,0,.01,.02):
        f.text(224,Y(v)+2.4,'0' if v==0 else f'{v:.2f}',7.6,MUTE,align=1)
        f.line(X(.48),Y(v),X(.60),Y(v),MUTE if v==0 else RULE)
    for t in (.48,.52,.56,.60):
        f.text(X(t),144,f'{t:.2f}',7.5,MUTE,align=.5)
    f.line(X(a.expected(960)),32,X(a.expected(960)),133,ORANGE,.85,[2,2])
    f.text(X(a.expected(960))+4,43,'0.547 s',7.4,ORANGE)
    for i,(s,hue,name) in enumerate([('',INK,'FD, VTI'),('i',TEAL,'FD, isotropic')]):
        vals=a.difference(data,s,'fd',960,True)[31:35]
        t=a.clock(960)[31:35]
        f.curve(X(t),Y(vals),hue,1.15,[3,2] if i else ())
        for u,v in zip(t, vals):
            f.dot(X(u),Y(v),hue,1.7)
        x=208+65*i
        f.line(x,21,x+12,21,hue,1.3,[3,2] if i else ())
        f.text(x+16,23.5,name,7.6,hue)
    direct=data['P1_fd_mean960'][22:26]
    for u,v in zip(t,direct*a.RU):
        f.line(X(u)-2.9,Y(v),X(u)+2.9,Y(v),ORANGE,1)
        f.line(X(u),Y(v)-2.9,X(u),Y(v)+2.9,ORANGE,1)
    f.text(349,23.5,'+  Direct VTI × -0.296',7.6,ORANGE)
    f.text(336,154,'Time from force peak (s)',7.4,MUTE,align=.5)


def waveform(f,data,method,arm):
    f.line(1,163,459,163)
    f.text(1,176,'C    Vertical displacement difference at 832 m',9,bold=True)
    f.line(248,173,262,173,INK,1.45)
    f.text(267,176,'FD',8,INK)
    f.line(291,173,305,173,TEAL,1.5,[4,2])
    f.text(310,176,arm,8,TEAL)
    f.rect(387,169,11,7,SHADE)
    f.text(402,176,'Error window',8,ORANGE)
    t=a.clock(832)
    select=(t>=.24-1.e-9)&(t<=.96+1.e-9)
    bound=max(np.abs(a.difference(data,s,m,832)[select]).max()
              for s in a.MEDIA.values() for m in ('fd',method))
    lim=np.ceil(bound*1.07*20)/20 if bound < 1 else np.ceil(bound*1.07*2)/2
    Y=lambda q:239-38*q/lim
    for i,(medium,s) in enumerate(a.MEDIA.items()):
        x=31+229*i
        X=lambda tt:x+187*(tt-.24)/.72
        fd=a.difference(data,s,'fd',832)
        pred=a.difference(data,s,method,832)
        metric=a.score(pred,fd,832)
        f.text(x,192,medium.capitalize() if s else medium,8.5,INK,bold=True)
        f.text(X(.96),192,f"Window error  {metric['error_pct']:.1f}%",8,ORANGE,bold=True,align=1)
        f.rect(X(a.expected(832)-.12),201,X(.48)-X(.24),76,SHADE)
        for v in (-lim,0,lim):
            f.line(x,Y(v),X(.96),Y(v),MUTE if v==0 else RULE)
            f.text(x-5,Y(v)+2.3,'0' if not v else f'{v:.2f}',7.3,MUTE,align=1)
        f.line(X(a.expected(832)),201,X(a.expected(832)),277,ORANGE,.75,[2,2])
        for u in np.arange(.24,1.,.12):
            f.text(X(u),289,f'{u:.2f}',7.3,MUTE,align=.5)
        f.curve(X(t[select]),Y(fd[select]),INK,1.45)
        f.curve(X(t[select]),Y(pred[select]),TEAL,1.5,[4,2])
    f.text(230,304,'Time from force peak (s)    /    Signed P1 minus P2 displacement in simulation units',8,MUTE,align=.5)


def draw(data, method='jepa', label='JEPA, seed 17', path=HERE/'returns.pdf'):
    f=Figure(path)
    geometry(f)
    plane(f,data)
    waveform(f,data,method,label)
    f.c.showPage()
    f.c.save()


if __name__=='__main__':
    with np.load(HERE/'traces.npz') as traces:
        draw(dict(traces))
