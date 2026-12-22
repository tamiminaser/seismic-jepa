"""Render article figures from the frozen R benchmark. No simulations.

Run from the repository root with Python, NumPy, Pillow and ReportLab.
All measurement and normalization choices are explicit below.
"""
from pathlib import Path
import json

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'engine' / 'multiscale' / 'results'
OUT = ROOT / 'paper' / 'figures'
W = 6.4 * 72
INK, MUTE, LINE = '#123348', '#425F70', '#C8D5DA'
TEAL, RUST, NAVY = '#00796B', '#B64D23', '#1A436B'


def read(stem):
    return json.loads((DATA / f'{stem}.json').read_text())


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


def waveforms():
    with np.load(DATA / 'observations.npz') as z:
        sec = [z['R1_section'], z['R1_jepa_17_section']]
        gathers = [z['R1_reference'][160:], z['R1_jepa_17_gather'][160:]]
    assert all(a.shape == (39, 48) for a in sec)
    assert all(a.shape == (40, 96) for a in gathers)
    expected = read('scores')['tail']['jepa']['rows']['R1']['17']['line']
    ref, pred = [a.astype(float) for a in gathers]
    np.testing.assert_allclose(np.linalg.norm(pred-ref)/np.linalg.norm(ref), expected)
    f = Figure('late_waveforms', 291, 'Late vertical motion in R1, training seed 17')
    left, w, step = 40., 121., 132.
    right = left+2*step+w
    for i, name in enumerate(('FD reference', 'JEPA', '3 × (JEPA − FD)')):
        f.text(left+i*step+w/2, 10, name, 'center', 9.6, bold=True)
    for a, top, h, dy, start, yticks, title, dx in (
            (sec, 16, w*39/48, .064, .064, (.5, 1., 1.5, 2.), 'Depth (km) at +2.80 s', .064),
            (gathers, 132, w*40/96, .020, 2.42, (2.5, 2.8, 3.1), 'Time (s)', .032)):
        scale = np.max(np.abs(a[0]))
        v, u = (data.astype(float)/scale for data in a)
        ny, nx = v.shape
        for i, data in enumerate((v, u, (u-v)*3)):
            x = left+step*i
            f.image(x, top, w, h, data)
            f.c.setStrokeColor(HexColor('#95AAB3'))
            f.c.setLineWidth(.42)
            f.c.rect(x, f.h-top-h, w, h, fill=0, stroke=1)
            for km in (0, 1, 2, 3):
                xk = x+(km/dx+.5)*w/nx
                f.line(xk, top+h, xk, top+h+2, MUTE)
                f.text(xk, top+h+10, str(km), 'center', 8, MUTE)
        f.vertical(9, top+h/2, title)
        for val in yticks:
            y = top+((val-start)/dy+.5)*h/ny
            f.line(left-2.3, y, left, y, MUTE)
            f.text(left-5, y+2.8, f'{val:.1f}', 'right', 8.2, MUTE)
        f.image(right+8, top, 6, h, np.linspace(1, -1, 256)[:,None])
        for val, pos in [('+1', top+6), ('0', top+h/2+3), ('−1', top+h)]:
            f.text(right+17, pos, val, size=8, color=MUTE)
    # Fixed central receiver chosen by geometry. No fitting or trace alignment.
    receiver = 48
    rx = receiver*.032
    f.text((left+right)/2, 204, 'Horizontal position x (km)', 'center', 8.6, bold=True)
    f.line(left, 209, right, 209)
    f.text(left, 220, f'Trace at x = {rx:.3f} km, z = 160 m', size=8.7, bold=True)
    styles = [(NAVY, (), 1.35), (TEAL, (4, 2), 1.4), (RUST, (1.7, 1.6), 1.1)]
    for x, label, (color, dash, width) in zip(
            (192, 253, 331), ('FD', 'JEPA', 'JEPA − FD'), styles):
        f.c.setDash(list(dash))
        f.line(x, 217, x+16, 217, color, width)
        f.c.setDash()
        f.text(x+20, 220, label, size=8.3, color=color, bold=True)
    xt = lambda t: left+(right-left)*(t-2.42)/.78
    ya = lambda a: 247-50*a
    for amp in (-.4, 0., .4):
        f.line(left, ya(amp), right, ya(amp), '#8CA5B1' if amp==0 else LINE)
        f.text(left-4, ya(amp)+2.5, ('0' if not amp else f'{amp:.1f}').replace('-', '−'),
               'right', 8, MUTE)
    f.vertical(9, 247, 'Amplitude')
    for t in (2.42, 2.60, 2.80, 3.00, 3.20):
        f.line(xt(t), 267, xt(t), 269, MUTE)
        f.text(xt(t), 277, f'{t:.2f}', 'center', 8, MUTE)
    f.text(right+12, 277, '(s)', size=8, color=MUTE)
    f.c.setLineJoin(1)
    for a, (color, dash, width) in zip((v[:, receiver], u[:, receiver], (u-v)[:, receiver]), styles):
        assert np.max(np.abs(a)) < .4
        f.c.setDash(list(dash))
        f.c.setLineWidth(width)
        f.c.setStrokeColor(HexColor(color))
        path = f.c.beginPath()
        for i, value in enumerate(a):
            (path.lineTo if i else path.moveTo)(xt(2.42+.02*i), f.h-ya(value))
        f.c.drawPath(path)
        f.c.setDash()
    f.text(left, 288, 'Each row shows vertical displacement divided by its FD peak magnitude. Traces use the gather scale.',
           size=8, color=MUTE)
    f.close()


def drift(rows):
    # Clip neither the volume nor the line: omit the near-silent start from the plot.
    bins = [d for d in rows if d["model"] == "jepa" and float(d["start_s"]) >= 0]
    f = Figure("drift", 202, "Errors over successive 400 ms intervals from the source peak")
    x = lambda t: 36 + 122*t
    y = lambda v: 155 - 4.1*v
    f.rect(x(2.4),y(32),x(3.2)-x(2.4),y(0)-y(32),'#FCF0E8')
    f.text(36,11,'Relative error (%)',size=9,bold=True)
    f.text(x(2.8),15,'Late interval','center',8.6,RUST,True)
    for v in (0,5,10,15,20,25,30):
        f.line(x(0),y(v),x(3.2),y(v))
        f.text(30,y(v)+2.8,str(v),'right',8,MUTE)
    f.line(x(1.6),y(32),x(1.6),y(0),'#7392A5',.7)
    f.text(x(1.6),15,'Graph starts near 1.6 s','center',8,MUTE)
    for t in range(9):
        tx=x(.4*t)
        f.line(tx,155,tx,159,MUTE)
        f.text(tx,168,f'{t*.4:.1f}', 'center',8,MUTE)
    f.text(447,168,'s','center',8,MUTE)
    for key,color,dx,title in [('volume_pct',TEAL,0,'3D volume'),
                               ('line_pct',RUST,115,'Vertical line'),
                               ('cumulative_volume_pct',NAVY,244,'Cumulative 3D from start')]:
        points=[(x(float(d["end_s"])-.2),y(float(d[key]))) for d in bins]
        for p,q in zip(points[:-1],points[1:]):
            f.line(*p,*q,color,1.55)
        for p in points:
            f.dot(*p,color,2.5)
        f.text(points[-1][0]+6,points[-1][1]+2.5,f'{float(bins[-1][key]):.1f}',size=8,color=color,bold=True)
        f.line(36+dx,190,51+dx,190,color,1.6)
        f.text(56+dx,193,title,size=8.4,color=color,bold=True)
    f.close()


def snapshots():
    """The same FD scale in each row. Symmetric signed colors and no residual gain."""
    with np.load(ROOT / 'explorer/sections.npz', allow_pickle=False) as z:
        assert int(z['seed'])==17 and int(z['y_m'])==1536
        assert list(z['shots'])==[f'R{x}' for x in range(1,9)]
        state = z['uz'][2]
        times = z['time_s']
    f=Figure('slices',392,'Vertical displacement for R3, y = 1536 m')
    w=126
    h=w*39/48
    for col, name in enumerate(('FD reference','Latent forecast','Forecast − FD')):
        f.text(49+137*col+w/2,11,name,'center',9.4,INK,True)
    for row,t in enumerate((.48,1.92,3.04)):
        i=np.flatnonzero(np.isclose(times,t))[0]
        a,b=state[:,i].astype(float)
        scale=max(np.abs(field).max() for field in (a,b,b-a))
        top=19+row*119
        f.text(2,top+h/2-3,f'+{t:.2f} s',size=8.6,bold=True)
        f.text(2,top+h/2+10,['Prefix','Graph','Graph'][row],size=8,color=MUTE)
        for col,v in enumerate((a,b,b-a)):
            left=49+col*137
            f.image(left,top,w,h,v/scale)
            for tick in (0,1,2,3):
                tx=left+(tick/.064+.5)*w/48
                f.line(tx,top+h,tx,top+h+2,MUTE)
                if row==2:f.text(tx,top+h+10,str(tick),'center',7.8,MUTE)
            for tick in (.5,1,1.5,2):
                ty=top+(tick/.064-.5)*h/39
                f.line(left-2,ty,left,ty,MUTE)
                if col==0:f.text(left-3,ty+2.2,f'{tick:g}','right',7.2,MUTE)
    f.text(49,388,'Horizontal position and depth in km',size=8.3,color=MUTE)
    f.text(282,388,'Negative',size=8.3,color='#164a85')
    f.image(322,380,76,9,np.linspace(-1,1,150)[None])
    f.text(403,388,'Positive',size=8.3,color='#b23817')
    f.close()


def surface():
    """Source geometry in plan and section. Every location is an input."""
    import sys
    sys.path.insert(0,str(ROOT/'engine/multiscale'))
    from cases_multi import TEST,shot
    f=Figure('geometry',186,'Source locations relative to the training bank')
    bank=np.array([s['design']['xyz'] for s in json.loads((ROOT/'engine/mobile/results/bank.json').read_text())])*32
    src=np.array([shot(k).xyz_m for k in TEST])
    for a,left,title in [(1,38,'Plan view   /   y (m)'),(2,272,'Vertical section   /   depth (m)')]:
        f.text(left,9,title,size=8.9,bold=True)
        tx=lambda xx: left+166*(xx-1130)/790
        ty=(lambda yy: 20+111*(1930-yy)/800) if a==1 else (lambda zz: 20+111*(zz-635)/640)
        for v in ([1200,1400,1600,1800] if a==1 else [700,900,1100,1250]):
            f.line(left,ty(v),left+166,ty(v))
            f.text(left-5,ty(v)+2.5,str(v),'right',7.2,MUTE)
        for v in [1200,1400,1600,1800]:
            f.line(tx(v),20,tx(v),131,'#DCE6E9')
            f.text(tx(v),143,str(v),'center',7.5,MUTE)
        if a==1:
            f.line(left,ty(1536),left+166,ty(1536),TEAL,1.1)
        for p in bank:f.dot(tx(p[0]),ty(p[a]),'#93AABB',1.8)
        for k,p in zip(TEST,src):
            x,y=tx(p[0]),ty(p[a])
            f.dot(x,y,RUST,2.8)
            dx,dy = ((4,9) if a==1 and k=='R3' else
                     (4,9) if a==1 and k=='R8' else
                     (-16,-2) if k in ('R2','R4') else
                     (4,8) if a==2 and k=='R8' else (4,-3))
            f.rect(x+dx-1,y+dy-6.5,11,8,'#FFFFFF')
            f.text(x+dx,y+dy,k,size=7.2,bold=True,color=INK)
        f.text(left+83,155,'x (m)','center',7.8,MUTE)
    f.dot(27,176,'#93AABB',2.3)
    f.text(34,179,'Training sites, before symmetry',size=8.1)
    f.dot(196,176,RUST,2.6)
    f.text(203,179,'Held-out source',size=8.1)
    f.line(300,176,312,176,TEAL,1.2)
    f.text(317,179,'Receiver line in plan',size=8.1)
    f.close()


def tables(rows):
    out = ROOT/'paper'
    def emit(name,head,body):
        top=' & '.join(r'\hd{'+k+'}' for k in head)+r'\\'
        (out/name).write_text('\n'.join([top,r'\midrule']+[' & '.join(row)+r'\\' for row in body])+'\n')
    keys=['warm_s','fd_s','full_volume_pct','late_volume_pct','full_line_pct','late_line_pct']
    data=np.array([[float(r[k]) for k in keys] for r in rows if r['model']=='jepa'])
    assert data.shape==(8,6)
    names=[r['shot'] for r in rows if r['model']=='jepa']+[r'\rowcolor{mist}\hd{Median}']
    emit('shots.tex',['Shot','Warm s','FD s','Full 3D','Late 3D','Full line','Late line'],
         [[k]+[f'{v:.3f}' for v in line] for k,line in zip(names,np.vstack([data,np.median(data,axis=0)]))])
    controls=[]
    scores=read('scores')
    for arm,label in [('jepa','Moving targets'),('free','No agreement'),('frozen','Frozen targets'),
                      ('plain','Unprojected'),('state','State only'),('direct','Direct training'),('fixed','Fixed POD')]:
        if arm=='jepa':gains=['---','---']
        else:
            test=scores['comparisons']['tail']['jepa_'+arm]['volume']
            gains=[f"{100*test['gain']:+.3f}",str(test['wins'])+'/8']
        controls.append([label]+[f"{100*scores[w][arm]['median'][key]:.3f}"
                     for w,key in [('full','volume'),('tail','volume'),('tail','line')]]+gains)
    emit('controls.tex',['Condition','Full 3D','Late 3D','Late line','Gain','Wins'],controls)


if __name__=='__main__':
    import csv
    OUT.mkdir(exist_ok=True)
    def load(name):
        with (ROOT/'benchmark'/name).open() as fp:
            return list(csv.DictReader(fp))
    waveforms()
    surface()
    snapshots()
    drift(load('drift.csv'))
    tables(load('shots.csv'))
