"""Audit the three displacement components and render two R1 spatial figures.

Run without arguments after study.py to regenerate the compact spatial archive.
Use --check on a fresh checkout. The plotting functions read the archive only.
"""
from itertools import product
import argparse
import csv
import io
import json

import numpy as np

from cases import OUT, SHOTS, TEST

FRAME = 34                      # -0.76 + 34 * 0.04 = 0.60 s
STEP = 64                       # common sample interval, metres
DIMS = (70, 39, 48, 48, 3)      # t,z,y,x,component
SOURCE = tuple(i // 2 for i in SHOTS['R1'][4:7])
SX, SY, SZ = SOURCE
SLICE = (SY, SX, SZ - 1)        # depth starts at 64 m
VIEWS = (('X-Z', 1), ('Y-Z', 2), ('X-Y', 0))
ARCHIVE = OUT / 'spatial.npz'
CSV = OUT / 'components.csv'
PLANES_CSV = OUT / 'planes.csv'


def regenerate():
    """Save framewise energies, not rounded display values or volume thumbnails."""
    from predict import load, predict
    from study import truth
    data = {}
    for key in TEST:
        u = truth(key)[0].reshape(DIMS)
        p = predict(load(key, True), SHOTS[key][7])[1]
        if key == 'R1':
            data['frame'] = np.array(FRAME)
            data['reference'] = u[FRAME].copy()
            data['prediction'] = p[FRAME].copy()
        energies = np.empty((2, 70, 3))
        by_plane = {name: np.zeros((2, DIMS[axis + 1])) for name, axis in VIEWS}
        for j, (q, y) in enumerate(zip(u, p)):
            ref = q.astype(np.float64).reshape(-1, 3)
            error = y.reshape(-1, 3) - ref
            for i, a in enumerate((error, ref)):
                energies[i, j] = np.einsum('ij,ij->j', a, a)
                power_z = (a[:, 2]**2).reshape(DIMS[1:4])
                for name, axis in VIEWS:
                    by_plane[name][i] += np.moveaxis(power_z, axis, 0).sum(axis=(1, 2))
        data[key] = energies
        for name in by_plane:
            data[key + '_' + name] = by_plane[name]
    verify(data)
    np.savez_compressed(ARCHIVE, **data)
    CSV.write_text(components_csv(data))
    PLANES_CSV.write_text(planes_csv(data))


def ratio(pair):
    return np.sqrt(pair[0] / pair[1])


def relative(p, q):
    ref = np.asarray(q, dtype=np.float64)
    return np.linalg.norm(p - ref) / np.linalg.norm(ref)


def totals(data, start=0):
    """Relative L2 norm by shot. Pool energies across components for column 4."""
    sums = np.array([data[k][:, start:, :].sum(axis=1) for k in TEST])
    sums = np.concatenate((sums, sums.sum(axis=-1, keepdims=True)), axis=2)
    return ratio(sums.transpose(1, 0, 2))


def components_csv(data):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(['shot', 'interval_s', 'ux_fraction', 'uy_fraction', 'uz_fraction',
                     'vector_fraction'])
    for start, interval in [(0, '(-0.80,2.00]'), (40, '(0.80,2.00]')]:
        writer.writerows([k, interval, *[format(x, '.10g') for x in row]]
                         for k, row in zip(TEST, totals(data, start)))
    return buf.getvalue()


def plane_stats(data, key, name, axis):
    # Plane RMS / volume RMS has a sqrt(n) factor because a plane has 1/n
    # as many samples as a volume. Use the same 70 snapshots for both.
    planes = data[key + '_' + name]
    volume = data[key][:, :, 2].sum(axis=1)
    rms = np.sqrt(planes * DIMS[axis+1] / volume[:, None])
    return np.stack([ratio(planes), rms[1], rms[0]], axis=1)


def planes_csv(data):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(['shot', 'plane', 'fixed_axis', 'coordinate_m', 'uz_fraction',
                     'reference_rms_over_volume_rms', 'residual_rms_over_volume_rms'])
    for key in TEST:
        for name, axis in VIEWS:
            stats = plane_stats(data, key, name, axis)
            writer.writerows([key, name, 'ZYX'[axis], (i + int(axis == 0))*STEP,
                              *[format(x, '.10g') for x in row]]
                             for i, row in enumerate(stats))
    return buf.getvalue()


def verify(data):
    """The three new energies must sum to the existing error at every frame."""
    report = json.loads((OUT / 'scores.json').read_text())
    with np.load(OUT / 'measurements.npz') as audit:
        for key in TEST:
            energy = data[key]
            if energy.shape != (2, 70, 3) or not np.isfinite(energy).all() or (energy < 0).any():
                raise ValueError('Invalid component energies for ' + key)
            np.testing.assert_allclose(energy.sum(axis=2), audit[key + '_latent_energy'],
                                       rtol=2.e-6, atol=1.e-20, equal_nan=False)
    with np.load(OUT / 'sections.npz') as sections:
        for key in TEST:
            for name, axis in VIEWS:
                obj = data[key + '_' + name]
                np.testing.assert_equal(obj.shape, (2, DIMS[axis+1]))
                np.testing.assert_allclose(obj.sum(axis=1), data[key][:, :, 2].sum(axis=1),
                                           rtol=1.e-9, equal_nan=False)
            section = [sections[key + '_' + k] for k in ('prediction', 'reference')]
            idx = round(SHOTS[key][5] / 2)
            np.testing.assert_allclose(ratio(data[key + '_X-Z'][:, idx]),
                                       relative(*section), rtol=1.e-5, equal_nan=False)
    for start, name in [(0, 'volume'), (40, 'volume_late')]:
        np.testing.assert_allclose(totals(data, start)[:, 3],
                                   [report['records'][k]['latent'][name] for k in TEST],
                                   rtol=2.e-6, equal_nan=False)
    np.testing.assert_equal(int(data['frame']), FRAME)
    with np.load(OUT / 'sections.npz') as old:
        for key in ('reference', 'prediction'):
            field = data[key]
            np.testing.assert_equal(field.shape, DIMS[1:])
            np.testing.assert_allclose(field[:, SY, :, 2], old['R1_' + key][FRAME],
                                       rtol=1.e-5, atol=1.e-7, equal_nan=False)
    q, p = [data[k].astype(np.float64) for k in ('reference', 'prediction')]
    for j, field in enumerate((p - q, q)):
        np.testing.assert_allclose((field**2).sum((0, 1, 2)), data['R1'][j, FRAME],
                                   rtol=1.e-10, equal_nan=False)


def check():
    with np.load(ARCHIVE) as data:
        verify(data)
        if components_csv(data) != CSV.read_text():
            raise ValueError('Component CSV does not match spatial archive')
        if planes_csv(data) != PLANES_CSV.read_text():
            raise ValueError('Plane CSV does not match spatial archive')
        print(f'Verified {len(TEST)} component records, {len(TEST)*DIMS[0]} frame energies and the R1 spatial frame.')


def component_table():
    with np.load(ARCHIVE) as data:
        a, b = totals(data), totals(data, 40)
    rows = []
    for i, name in enumerate((r'$u_x$', r'$u_y$', r'$u_z$', 'Vector')):
        full, late = a[:, i], b[:, i]
        rows.append([name, f'{100*np.median(full):.4f}', f'{100*np.median(late):.4f}',
                     f'{100*full.max():.4f}', TEST[np.argmax(full)]])
    return rows


def panels():
    with np.load(ARCHIVE) as data:
        u, v = [data[k][:, :, :, 2].astype(np.float64) for k in ('reference', 'prediction')]
    error = v - u
    peak = max(abs(u).max(), abs(v).max())
    # A single gain for all three planes and all three-dimensional views.
    gain = max(1, int(peak / abs(error).max())) if np.any(error) else 1
    return (u / peak, v / peak, error * gain / peak), peak, gain


# Orthographic projection. The camera looks down and toward +Y from the -Y face.
az, el = np.deg2rad([36., 26.])
sa, ca, se, ce = np.sin(az), np.cos(az), np.sin(el), np.cos(el)
BASIS = np.array([[ca, sa, 0.], [sa * se, -ca * se, ce], [sa * ce, -ca * ce, -se]])
LIMIT = np.array([47., 47., 38.])
SPAN = 74.
LEVEL = .10


def trilinear(a, xyz):
    """Interpolate z,y,x samples at arbitrary x,y,z points inside the box."""
    x, y, z = xyz.T
    ix, iy, iz = np.minimum(xyz.astype('i'), [46, 46, 37]).T
    tx, ty, tz = x - ix, y - iy, z - iz
    def along_x(k, j):
        return (1 - tx) * a[k, j, ix] + tx * a[k, j, ix + 1]
    def xy(k):
        return (1 - ty) * along_x(k, iy) + ty * along_x(k, iy + 1)
    return (1 - tz) * xy(iz) + tz * xy(iz + 1)


def isosurface(field, n=410):
    """First crossing of signed thresholds, including caps on the sampled box."""
    from PIL import Image
    right, down, eye = BASIS
    uv = (np.arange(n) + .5 - n/2) * SPAN / n
    pos = (LIMIT / 2 + uv[:, None, None] * down + uv[None, :, None] * right).reshape(-1, 3)
    hi, lo = -pos / eye, (LIMIT - pos) / eye
    back = np.minimum(hi, lo).max(axis=1)
    front = np.maximum(hi, lo).min(axis=1)
    ids = np.flatnonzero(front >= back)
    # Distance along each ray is measured in lattice intervals. Check a final
    # fractional step on the back wall, then refine the first crossing.
    depth = front.copy()
    hit = np.zeros(len(pos), bool)
    step = .42
    def points(ix, z):
        return np.clip(pos[ix] + z[:, None] * eye, 0, LIMIT)
    while len(ids):
        val = trilinear(field, points(ids, depth[ids]))
        hit[ids] = np.abs(val) >= LEVEL
        ids = ids[(~hit[ids]) & (depth[ids] > back[ids])]
        depth[ids] = np.maximum(back[ids], depth[ids] - step)
    i = np.flatnonzero(hit)
    near = np.minimum(front[i], depth[i] + step)
    far = depth[i]
    for _ in range(5):
        mid = .5 * (near + far)
        inside = abs(trilinear(field, points(i, mid))) >= LEVEL
        near, far = np.where(inside, near, mid), np.where(inside, mid, far)
    xyz = points(i, far)
    value = trilinear(field, xyz)
    normal = np.stack([trilinear(g, xyz) for g in np.gradient(field)[::-1]], axis=1)
    normal *= -np.sign(value[:, None])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-10)
    cap = front[i] == far
    axes = np.argmin(np.minimum(xyz[cap], LIMIT - xyz[cap]), axis=1)
    normal[cap] = np.eye(3)[axes] * np.sign(eye)
    light = .74 * eye - .58 * down - .34 * right
    shade = .42 + .58 * np.maximum(0, normal @ light)
    shade *= .90 + .09 * far / 38.
    color = np.where(value[:, None] > 0, [241, 96, 53], [37, 146, 201])
    image = np.full((n*n, 3), 255, dtype='u1')
    image[i] = np.clip(color * shade[:, None] + 28, 0, 255).astype('u1')
    rgb = Image.fromarray(image.reshape(n, n, 3))
    rgb.putalpha(Image.fromarray((255 * hit.reshape(n, n)).astype('u1')))
    return rgb


def draw_volume(out, label, fields, gain):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader

    c = Canvas(str(out), pagesize=(620, 232), invariant=1)
    c.setTitle('R1 signed vertical displacement in three dimensions')
    titles = ('Direct FD', 'Latent prediction', f'Residual   x {gain:,}')
    for j, (field, title) in enumerate(zip(fields, titles)):
        left, bottom, width = j * 207, 8, 204
        def project(q):
            x, y, _ = BASIS @ (q - LIMIT / 2)
            return left + width * (.5 + x / SPAN), bottom + width * (.5 - y / SPAN)
        label(c, left + 11, 216, title, bold=True, sz=13)
        visible = []
        for corner in product((0, 1), repeat=3):
            pt = LIMIT * corner
            for axis in range(3):
                if corner[axis]:
                    continue
                q = pt.copy()
                q[axis] = LIMIT[axis]
                # Hidden edges are dashed and occluded by the field.
                away = sum(corner[k] != (BASIS[2, k] > 0) for k in range(3) if k != axis)
                if away == 2:
                    c.setLineWidth(.45)
                    c.setStrokeColor(HexColor('#93a4b0'))
                    c.setDash([1.5, 3])
                    c.line(*project(pt), *project(q))
                else:
                    visible.append((project(pt), project(q), away == 1))
        c.drawImage(ImageReader(isosurface(field)), left, bottom, width, width, mask='auto')
        c.setDash([])
        for a, b, back in visible:
            c.setLineWidth(.45 if back else .8)
            c.setStrokeColor(HexColor('#93a4b0' if back else '#617888'))
            c.line(*a, *b)
        for axis, anchor, dx, dy in [('X', [.5, 0, 1], -3, -12),
                                     ('Y', [1, .5, 1], 4, -11),
                                     ('Z', [0, 0, .5], -10, -3)]:
            x, y = project(LIMIT * anchor)
            direction = BASIS[:2, 'XYZ'.index(axis)] * [1., -1.]
            direction /= np.linalg.norm(direction)
            base = np.array([x, y]) - 3 * direction
            side = np.array([direction[1], -direction[0]])
            c.setStrokeColor(HexColor('#435D70'))
            c.setLineWidth(.95)
            for sign in (-1, 1):
                c.line(x, y, *(base + sign*1.5*side))
            label(c, x + dx, y + dy, axis, bold=True, sz=10)
    c.save()


def diverging(v):
    a = np.clip(v, -1, 1)[..., None]
    return (np.array([251, 250, 247]) + np.maximum(0, a) * [-53, -181, -206]
            + np.maximum(0, -a) * [-230, -152, -85]).astype('u1')


def draw_sections(out, label, fields, peak, gain):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader
    from PIL import Image

    c = Canvas(str(out), pagesize=(620, 534), invariant=1)
    c.setTitle('R1 slices through the source in three orthogonal planes')
    w = 151
    for j, title in enumerate(('Direct FD', 'Latent prediction', f'Residual   x {gain:,}')):
        label(c, 108 + 174*j, 519, title, bold=True, sz=13)
    top = 506
    for row, ((name, axis), index) in enumerate(zip(VIEWS, SLICE)):
        slices = [np.take(f, index, axis=axis) for f in fields]
        h = w * slices[0].shape[0] / 48
        err = relative(slices[1], slices[0])
        label(c, 0, top - 13, name, bold=True, sz=13)
        label(c, 0, top - 28, 'YXZ'[row] + ' = ' + str((index + (row == 2))*STEP) + ' m', sz=10)
        label(c, 0, top - 53, 'Plane error', color='#435D70', sz=10)
        label(c, 0, top - 68, f'{100*err:.4f}%', color='#007665', bold=True, sz=12)
        for j, v in enumerate(slices):
            left = 108 + j*174
            img = Image.fromarray(diverging(v)).resize((576, len(v)*12), Image.Resampling.NEAREST)
            c.drawImage(ImageReader(img), left, top - h, w, h)
            c.setStrokeColor(HexColor('#bdcdd3'))
            c.setLineWidth(.5)
            c.rect(left, top - h, w, h)
            sx = left + ((SX, SY, SX)[row] + .5)*w/48
            sy = top - ((SZ - 1, SZ - 1, SY)[row] + .5)*w/48
            c.setStrokeColor(HexColor('#122e44'))
            c.setFillColor(HexColor('#f7c652'))
            c.circle(sx, sy, 2.4, stroke=1, fill=1)
            for tick in (0, 16, 32, 47):
                label(c, left + (tick+.5)*w/48, top - h - 11, f'{tick*STEP*.001:.2f}',
                      sz=9.5, color='#435d70', center=True)
            if j == 0:
                start = int(row != 2)
                for tick in (0, 16-start, 32-start, len(v)-1):
                    label(c, 92, top - (tick+.5)*w/48 - 3, f'{(tick+start)*STEP*.001:.2f}',
                          sz=9.5, color='#435d70', center=True)
        top -= h + 26
    scale = np.linspace(-1, 1, 256)[None, :]
    c.drawImage(ImageReader(Image.fromarray(diverging(scale))), 108, 12, 158, 8)
    label(c, 92, 12, f'-{peak:.2f}', sz=10, center=True)
    label(c, 284, 12, f'+{peak:.2f}', sz=10, center=True)
    label(c, 326, 12, 'Vertical displacement   /   arbitrary units', color='#435d70', sz=11)
    c.save()


def figures(directory, label):
    fields, peak, gain = panels()
    draw_volume(directory / 'volume.pdf', label, fields, gain)
    draw_sections(directory / 'orthogonal.pdf', label, fields, peak, gain)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Audit shipped results only')
    if not parser.parse_args().check:
        regenerate()
    check()
