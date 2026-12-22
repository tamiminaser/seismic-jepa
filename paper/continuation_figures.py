"""Render three article figures from archived Milestone 1E arrays. No simulations.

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
DATA = ROOT / 'multiscale' / 'results'
OUT = ROOT / 'figures'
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
    for i, name in enumerate(('FD reference', '1E JEPA', '3 × (JEPA − FD)')):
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
            (192, 253, 331), ('FD', '1E JEPA', 'JEPA − FD'), styles):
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


def paired():
    effects = read('scores')['comparisons']['tail']
    groups = [
        ('A', 'Comparison with earlier and alternative fits', 5, [
            ('jepa_previous', '1E JEPA vs 1D JEPA'),
            ('state_previous_state', 'State only vs its 1D start'),
            ('jepa_direct', '1E JEPA vs direct training'),
            ('jepa_fixed', '1E JEPA vs fixed POD')]),
        ('B', 'Matched training controls on an expanded scale', .4, [
            ('jepa_free', '1E JEPA vs no consistency'),
            ('jepa_frozen', '1E JEPA vs frozen teacher'),
            ('jepa_plain', '1E JEPA vs unprojected'),
            ('jepa_state', '1E JEPA vs state only')])]
    f = Figure('paired_effects', 244, 'Paired gains in 3D accuracy over the last 0.80 s')
    for i, (letter, heading, limit, labels) in enumerate(groups):
        top = 2 + i*110
        f.text(3, top+8, letter, size=9.7, color=TEAL, bold=True)
        f.text(18, top+8, heading, size=9.2, bold=True)
        f.text(399, top+8, 'Gain (%)', 'right', 8.5, bold=True)
        f.text(452, top+8, 'Wins', 'right', 8.5, bold=True)
        f.line(3, top+14, 456, top+14, LINE, .7)
        x = lambda val: 234+105*val/limit
        for t in ([-5, -2.5, 0, 2.5, 5] if i==0 else [-.4, -.2, 0, .2, .4]):
            f.line(x(t), top+15, x(t), top+86, INK if not t else LINE, .72 if not t else .48)
            f.text(x(t), top+96, (f'{t:+g}' if t else '0').replace('-', '−'),
                   'center', 8.1, MUTE if t else INK)
        for j, (key, label) in enumerate(labels):
            e = effects[key]['volume']
            med = 100*e['gain']
            a, b = np.array(e['ci'])*100
            assert -limit <= a <= med <= b <= limit
            np.testing.assert_allclose(np.median(list(e['shots'].values())), e['gain'])
            assert sum(v > 0 for v in e['shots'].values()) == e['wins']
            pos = top+24+17.7*j
            color = TEAL if med > 0 else RUST
            f.text(3, pos+3, label, size=8.55)
            f.line(x(a), pos, x(b), pos, color, 1.4)
            for end in (x(a), x(b)):
                f.line(end, pos-3.5, end, pos+3.5, color, 1.05)
            f.dot(x(med), pos, color)
            f.text(399, pos+3, f'{med:+.3f}'.replace('-', '−'), 'right', 8.8, color, True)
            f.text(452, pos+3, f"{e['wins']} / 8", 'right', 8.6, INK)
    f.line(3, 218, 456, 218)
    f.text(3, 230, 'Paired median gain in late 3D error (%)', size=8.7, bold=True)
    f.text(456, 230, 'Positive values favor the first model.', 'right', 8.5, TEAL, True)
    f.text(3, 241, 'Dots show medians. Intervals cover the central 95% of 20,000 paired bootstrap resamples of eight shots.',
           size=8, color=MUTE)
    f.close()


def limits():
    span, diag = (read(file)['median'] for file in ('span', 'diagnostic'))
    f = Figure('direct_limits', 228, 'Direct and recurrent errors on the same 32 late motion channels')
    f.text(3, 10, 'Lead', size=9, bold=True)
    entries = [('Direct jump', RUST), ('Jump error floor', NAVY), ('Recurrent JEPA', TEAL)]
    for x, (label, color) in zip((67, 181, 321), entries):
        f.rect(x, 3.4, 13, 6.5, color)
        f.text(x+17, 10, label, size=8.8, color=color, bold=True)
    f.line(3, 17, 456, 17)
    xp = lambda u: 53+3.92*u
    for tick in range(0, 101, 20):
        f.line(xp(tick), 20, xp(tick), 196, MUTE if tick==0 else LINE)
        f.text(xp(tick), 207, str(tick), 'center', 8.3, MUTE)
    for i, h in enumerate((1,2,4,8)):
        s, d = span[str(h)], diag[str(h)]
        np.testing.assert_allclose(s['error32'], d['jump_late'])
        assert 0 < s['floor32'] <= s['error32'] < 1
        top = 22+44*i
        f.text(46, top+21, f'{80*h} ms', 'right', 8.9, bold=True)
        for j, (value, (_, color)) in enumerate(zip(
                (s['error32'], s['floor32'], d['jepa_feature']), entries)):
            y = top+12*j
            f.rect(xp(0), y, xp(value*100)-xp(0), 7.8, color)
            f.text(xp(value*100)+4, y+6.9, f'{value*100:.2f}', size=8.2, color=color, bold=True)
    f.text(249, 222, 'Median relative error on 32 late motion channels (%)', 'center', 9.2, bold=True)
    f.close()


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    waveforms()
    paired()
    limits()
