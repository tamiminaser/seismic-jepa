"""Plot archived X-Z shot sections without loading models or rerunning solvers."""
from io import BytesIO

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from cases3d import OUT, grid, spec
from score import ENERGY, EXAMPLES, SNAP


# Codes follow earth.ROCK. Salt and limestone can have similar vertical P
# speeds, so use distinct unit colours instead of a speed ramp here.
ROCKS = (
    ('Shallow rock', '#b5c9d6'), ('Marine shale', '#50779a'),
    ('Channel sand', '#1db5a3'), ('Siltstone', '#a39c89'),
    ('Seal shale', '#967290'), ('Reservoir sand', '#f3bc4e'),
    ('Limestone', '#89b4ae'), ('Lower shale', '#4b496d'),
    ('Basal rock', '#b96648'), ('Salt', '#fff5d8'),
)
INK, SLATE, TEAL, LINE = '#122e44', '#435d70', '#007665', '#c4d2d7'
TAGS = ('ref', 'jepa', 'modal_ema')
TITLES = ('Rock unit', 'Direct FD', 'Projected JEPA', 'Modal EMA')
W, H = 460, 354
CELL = 1.875
MAP_W, MAP_H = CELL * 48, CELL * 39
LEFT = 78
PITCH = 97


def signed(a):
    """Blue for negative displacement, ivory at zero, rust for positive."""
    v = np.clip(a, -1., 1.)[..., None]
    return np.rint([250., 249., 244.] + np.maximum(v, 0)*[-58, -187, -211]
                   + np.maximum(-v, 0)*[-235, -163, -105]).astype(np.uint8)


def letter(c, x, y, value, size=8, color=INK, bold=False, align='left'):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
    draw = {'left': c.drawString, 'right': c.drawRightString, 'center': c.drawCentredString}
    draw[align](x, y, str(value))


def image(c, array, x, top, width, height):
    img = Image.fromarray(array)
    # Render block edges at print resolution, without smoothing grid samples.
    img = img.resize((img.width*8, img.height*8), Image.Resampling.NEAREST)
    c.drawImage(ImageReader(img), x, top-height, width, height)
    c.setStrokeColor(HexColor(LINE))
    c.setLineWidth(.38)
    c.rect(x, top-height, width, height, fill=0, stroke=1)


def row(c, top, key, archive):
    source = spec(key)
    sx, sy, sz = source['xyz_m']
    # Match score.record() and score.collect(), including ties to even.
    iy = round(sy / 64)
    codes = grid(key)[2:80:2, 2*iy, ::2]
    palette = np.array([list(bytes.fromhex(h[1:])) for _, h in ROCKS], dtype=np.uint8)
    fields = np.stack([archive[f'{key}_{t}_slice'] for t in TAGS]).astype(np.float64)
    if fields.shape != (3, 39, 48) or not np.isfinite(fields).all():
        raise ValueError(f'Missing or malformed section for {key}')
    peak = np.max(np.abs(fields))
    norm = np.linalg.norm(fields[0])
    if norm == 0:
        raise ValueError(f'Zero reference amplitude for {key}')
    errors = [100*np.linalg.norm(u-fields[0])/norm for u in fields[1:]]
    left = 1
    letter(c, left, top-9, key, 11, TEAL, True)
    letter(c, left, top-20, source['family'].capitalize(), 9, INK, True)
    mechanism = {'rotated_force': 'Rotated force', 'double_couple': 'Double couple'}
    letter(c, left, top-34, mechanism.get(source['mechanism'], source['mechanism']), 7.7, SLATE)
    letter(c, left, top-44, f"{source['hz']:.2f} Hz", 7.7, SLATE)
    letter(c, left, top-57, f'Y = {iy*64} m', 7.7, INK)
    letter(c, left, top-68, f'Peak {peak:.3g}', 8.2, INK, True)

    for j, rgb in enumerate([palette[codes], *signed(fields/peak)]):
        x = LEFT + PITCH*j
        image(c, rgb, x, top, MAP_W, MAP_H)
        if j == 0:
            # Project only onto the geology panel. The source may sit 32 m
            # to either side of the common sample plane.
            c.setFillColor(HexColor('#ffdf5a'))
            c.setStrokeColor(HexColor('#102636'))
            c.setLineWidth(.9)
            c.circle(x + (sx/64+.5)*CELL, top - (sz/64-.5)*CELL, 2.45, fill=1)
            for iz in (0, 15, 38):
                letter(c, x-3, top-(iz+.5)*CELL-2.2, f'{.064*(iz+1):.2f}', 7.2, SLATE,
                       align='right')
        if j < 2:
            for ix in (0, 24, 47):
                align = 'left' if ix == 0 else 'right' if ix == 47 else 'center'
                letter(c, x+(ix+.5)*CELL, top-MAP_H-9, f'{ix*.064:.2f}', 7.2, SLATE, align=align)
        else:
            value = f'{errors[j-2]:.3g}%'
            letter(c, x+MAP_W/2, top-MAP_H-9, 'Slice error  '+value, 7.8, INK,
                   align='center')


def render(archive):
    """Return a PDF containing the three preselected sections in score.py."""
    output = BytesIO()
    c = Canvas(output, pagesize=(W,H), invariant=1)
    t = (SNAP+1)*.04-.80
    c.setTitle(f'Geology and vertical displacement at {t:.2f} s')
    letter(c, 1, H-10, f'{t:.2f} s', 9.5, INK, True)
    for j, title in enumerate(TITLES):
        letter(c, LEFT + PITCH*j + MAP_W/2, H-10, title, 9.5, INK, True, 'center')
    for j, key in enumerate(EXAMPLES):
        row(c, H-17-j*91, key, archive)

    # Geology key and a common signed displacement legend.
    for i, (name, color) in enumerate(ROCKS):
        x, y = 1 + 92*(i % 5), 50 - 12*(i // 5)
        c.setStrokeColor(HexColor('#a8bac2'))
        c.setFillColor(HexColor(color))
        c.setLineWidth(.3)
        c.rect(x, y, 8, 7, stroke=1, fill=1)
        letter(c, x+12, y, name, 7.8)
    c.setStrokeColor(HexColor('#102636'))
    c.setFillColor(HexColor('#ffdf5a'))
    c.setLineWidth(.85)
    c.circle(5, 17, 2.5, fill=1)
    letter(c, 13, 14, 'Source projection', 8)
    letter(c, 94, 14, 'Vertical displacement', 8, INK, True)
    letter(c, 211, 14, '-peak', 7.8, SLATE, align='right')
    image(c, signed(np.linspace(-1, 1, 256)[None, :]), 217, 21, 134, 7)
    letter(c, 284, 4, '0', 7.5, SLATE, align='center')
    letter(c, 357, 14, '+peak', 7.8, SLATE)
    letter(c, 459, 14, 'X, depth in km', 7.8, SLATE, align='right')
    c.save()
    return output.getvalue()


if __name__ == '__main__':
    with np.load(ENERGY, allow_pickle=False) as samples:
        pdf = render(samples)
    (OUT / 'sections.pdf').write_bytes(pdf)
