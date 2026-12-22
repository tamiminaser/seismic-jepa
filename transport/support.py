"""Structural propagation checks. No training, test-bank access or FD solve.

Run 'python transport/support.py' to recompute and check the archived results.
Use --write to regenerate the two small files from the public code and weights.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'support'
sys.path.insert(0, str(ROOT / 'wave'))
import tokens
from earth import ROCK

H, DT = 128., .040
PASSES = (1, 2, 3)
MODES = ('qP', 'qSV', 'SH')
# Offsets in physical (x,y,z) order. VTI symmetry axis is z.
OFFSETS = ((8, 0, 0), (0, 0, 8), (8, 8, 0), (8, 0, 8),
           (8, 8, 8), (8, 0, 6), (6, 0, 8), (8, 4, 4))
XYZ = np.stack(np.unravel_index(np.arange(tokens.N), tokens.G), axis=1)[:, ::-1]
ORIGIN = np.array(tokens.G[::-1]) // 2
OFFSET = XYZ - ORIGIN
DIST = abs(OFFSET).max(axis=1)
CENTER = np.flatnonzero(DIST == 0).item()


def graph_test():
    """Positive filter provides an attainable upper bound on dependency support."""
    adj = tokens.ADJ
    assert adj.shape == (tokens.N, 26)
    # The saved volume has 64 m spacing. Confirm the origin positions of
    # every packed block in (x, y, z) order, including the last depth plane.
    coords = np.indices((39, 48, 48))[::-1].transpose(1, 2, 3, 0)
    np.testing.assert_array_equal(tokens.pack(coords[None])[0, :, :3]*64., XYZ*H)
    assert abs(XYZ[adj] - XYZ[:, None, :]).max() == 1
    # All three schedules reuse the identical 27 positive weights, no fit.
    weight = np.full(27, 1 / 27)
    result = {}
    for n in PASSES:
        # Simultaneous opposite point impulses. Nonnegative coefficients
        # prevent cancellation, so exact nonzero support is the reachable set.
        x = np.zeros((tokens.N, 2))
        x[CENTER] = [1., -1.]
        first = np.full(tokens.N, -1)
        first[CENTER] = 0
        counts = []
        for frame in range(1, int(np.ceil(DIST.max()/n)) + 1):
            for _ in range(n):
                x = weight[0]*x + (x[adj]*weight[None, 1:, None]).sum(axis=1)
            np.testing.assert_array_equal(x[:, 0], -x[:, 1])
            reached = x[:, 0] > 0.
            np.testing.assert_array_equal(reached, DIST <= n*frame)
            first[(first < 0) & reached] = frame
            counts.append(int(reached.sum()))
        np.testing.assert_array_equal(first, (DIST+n-1)//n)
        result[str(n)] = dict(first_eight_blocks_ms=round(first[DIST == 8][0]*DT*1000),
                              reached_by_frame=counts, weights=len(weight),
                              axial_reach_m_per_s=n*H/DT)
    return result


def stiffness(rock):
    # Density-normalized VTI stiffnesses. The qP/qSV matrix uses C13+C44.
    _, vp, vs, _, eps, delta, gamma = rock
    c33, c44 = vp**2, vs**2
    cross = np.sqrt((c33-c44)*(c33-c44+2*delta*c33))
    return (1+2*eps)*c33, c33, c44, (1+2*gamma)*c44, cross


def ray_map(rock, theta):
    """Map a phase normal to radial/vertical group components in a VTI solid."""
    a, c, l, n, b = stiffness(rock)
    s, z = np.sin(theta), np.cos(theta)
    x, y, w = a*s*s+l*z*z, l*s*s+c*z*z, b*s*z
    dx, dy, dw = 2*(a-l)*s*z, 2*(l-c)*s*z, b*(z*z-s*s)
    gap = np.hypot(x-y, 2*w)
    dgap = ((x-y)*(dx-dy)+4*w*dw)/gap
    lam = np.array([(x+y+gap)/2, (x+y-gap)/2, n*s*s+l*z*z])
    dlam = np.array([(dx+dy+dgap)/2, (dx+dy-dgap)/2, 2*(n-l)*s*z])
    v = np.sqrt(lam)
    dv = dlam/(2*v)
    return v, v*s+dv*z, v*z-dv*s


def independent_gradient(rock, theta):
    """Numerical gradient of omega via a separate eigensolver on wave vectors."""
    a, c, l, n, b = stiffness(rock)

    def omega(x, z):
        pq = np.linalg.eigvalsh([[a*x*x+l*z*z, b*x*z], [b*x*z, l*x*x+c*z*z]])
        return np.sqrt([pq[1], pq[0], n*x*x+l*z*z])

    h = 1.e-5
    x, z = np.sin(theta), np.cos(theta)
    return np.array([(omega(x+h,z)-omega(x-h,z))/(2*h),
                     (omega(x,z+h)-omega(x,z-h))/(2*h)])


def ray_test():
    rows = []
    theta = np.linspace(0., np.pi/2, 16385)
    worst = 0.
    for rock in ROCK:
        _, radial, vertical = ray_map(rock, theta)
        angles = np.arctan2(radial, vertical)
        # A non-monotone map could produce multiple arrivals. Do not silently
        # treat a triplicating branch as a single-valued function.
        if np.any(np.diff(angles, axis=1) <= 0):
            raise ValueError(f'Nonmonotone angular map for {rock[0]}')
        for x, y, z in OFFSETS:
            distance = H*np.linalg.norm([x, y, z])
            angle = np.arctan2(np.hypot(x,y), z)
            for i, mode in enumerate(MODES):
                th = np.interp(angle, angles[i], theta)
                phase, gr, gz = ray_map(rock, th)
                vector = np.array([gr[i],gz[i]])
                fd = independent_gradient(rock, th)[:, i]
                worst = max(worst, float(abs(fd-vector).max()))
                assert abs(np.arctan2(*vector)-angle) < 1.e-7
                group = np.linalg.norm(vector)
                if rock[0] == 'Rock salt':
                    # Independent isotropic limit for all directions.
                    np.testing.assert_allclose(group, rock[1 if i == 0 else 2])
                arrival = distance/group
                first_frame = int(np.ceil(arrival/DT-1.e-12))
                radius = max(x,y,z)
                rows.append(dict(material=rock[0], mode=mode, x_blocks=x, y_blocks=y,
                                 z_blocks=z, ray_deg=round(np.degrees(angle),5),
                                 normal_deg=round(np.degrees(th),5),
                                 phase_m_per_s=round(phase[i],4),
                                 group_m_per_s=round(group,4),
                                 travel_ms=round(1000*arrival,4),
                                 first_sample=first_frame,
                                 **{'reach_frame_'+str(n):(radius+n-1)//n for n in PASSES}))
    assert worst < 1.e-4
    late = {str(n):{m:sum(int(r['reach_frame_'+str(n)] > r['first_sample'])
                          for r in rows if r['mode'] == m)
                    for m in MODES} for n in PASSES}
    assert late['1']['qP'] > 0
    assert not any(late['2'].values()) and not any(late['3'].values())
    print('Max analytic vs numerical group component mismatch (m/s)', worst)
    return rows, dict(materials=len(ROCK), directions=len(OFFSETS),
                      late_counts=late, gradient_tolerance_m_per_s=1.e-4)


def plane_test():
    """A signed compact causal challenge for the old one-exchange recurrence."""
    rock = next(row for row in ROCK if row[0] == 'Fast basal unit')
    _, vp, vs, rho, eps, delta, gamma = rock
    v = vp*np.sqrt(1+2*eps)
    width = 320.
    frame = 5
    # A right-travelling displacement pulse. Both historical frames are
    # exact samples of the same homogeneous longitudinal solution.
    def pulse(x):
        return np.where(abs(x) < width, np.cos(np.pi*x/(2*width))**2, 0.)

    x = OFFSET[:, 0]*H
    def exact_patch(t):
        field = np.zeros((*tokens.G,2,2,2,3))
        field[..., 0] = pulse(x.reshape(*tokens.G,1,1,1)+np.array([-32.,32.])-v*t)
        return field.reshape(tokens.N, 24)

    patch = exact_patch(0.)
    older = exact_patch(-DT)
    receive = np.flatnonzero(np.all(OFFSET == [8,0,0], axis=1)).item()
    sample = x[receive]+np.array([-32.,32.])
    positive = pulse(sample-v*frame*DT)
    active = np.any((patch != 0.) | (older != 0.), axis=1)
    nearest = int(abs(OFFSET[active,0]-8).min())
    assert nearest > frame and np.all(positive > .9)
    # Run the actual frozen JEPA mixer with no later forcing. This is a
    # controlled sampled state intervention without a source-specific fit.
    enc, dec, weight = tokens.checkpoint('jepa')
    speed = np.full((tokens.N,1), vp/3200-1)
    aux = np.tile([vs/1700-1,rho/2350-1,eps-.08,delta-.03,gamma-.06,0.],
                  (tokens.N,1))
    aux[XYZ[:,2]==0,-1] = 1.
    responses = []
    for sign in (1., -1.):
        now = sign*patch@enc.T
        old, drive = sign*older@enc.T, np.zeros_like(now)
        for step in range(1, nearest+1):
            feat = tokens.features(now,old,now[tokens.ADJ],speed,aux,drive)
            old,now = now,feat@weight
            if step == frame:
                responses.append((now[receive]@dec)[[0,3]].tolist())
            if step < nearest:
                assert np.all(now[receive] == 0.)
            else:
                assert np.any(now[receive] != 0.)
    return dict(material=rock[0], half_width_m=width, speed_m_per_s=float(v),
                time_ms=round(frame*DT*1000), sample_x_m=sample.tolist(),
                analytic_positive=positive.tolist(), analytic_negative=(-positive).tolist(),
                frozen_positive=responses[0], frozen_negative=responses[1],
                first_nonzero_token_frame=nearest)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the numerical assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    rays, checks = ray_test()
    results = dict(impulses=graph_test(), rays=checks, pulse=plane_test())
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rays[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rays)
    js, csvpath = OUT/'summary.json', OUT/'directions.csv'
    if args.write:
        OUT.mkdir(exist_ok=True)
        js.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        csvpath.write_text(data.getvalue())
    archived = json.loads(js.read_text())
    for key in ('impulses','rays'):
        assert results[key] == archived[key]
    for key,value in results['pulse'].items():
        if isinstance(value,str):
            assert value == archived['pulse'][key]
        else:
            np.testing.assert_allclose(value,archived['pulse'][key],atol=1.e-9)
    with csvpath.open(newline='') as f:
        truth = list(csv.DictReader(f))
    assert len(truth) == len(rays)
    for row, target in zip(rays,truth):
        for key,value in row.items():
            if isinstance(value,str):
                assert value == target[key]
            else:
                assert abs(float(target[key])-value) < 1.1e-4
    print('Verified signed support, frozen mixer and group-ray travel times.')
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
