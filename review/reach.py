"""Read-only check of the spatial dependency graph of the 2026 patch model.

From the repository root run 'python review/reach.py'. No waveforms, fitting,
compiler, or reference simulations required. Only NumPy and the model inputs.
"""
import sys
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'wave'))
import tokens
import blind

# wave/model.py exports displacements every 64 m and 0.040 s.
# Each call of tokens.predict uses exactly one neighbor gather per interval.
SAMPLE_M, DT_S = 64., .040


def audit():
    xyz = np.stack(np.unravel_index(np.arange(tokens.N), tokens.G), axis=1)
    reach = abs(xyz[tokens.ADJ] - xyz[:, None, :]).max(axis=(0, 1))
    # Check the grouping of adjacent output sites rather than assuming a stride.
    grid = np.indices((39, 48, 48)).transpose(1, 2, 3, 0)
    blocks = tokens.pack(grid[None]).reshape(*tokens.G, 8, 3)
    stride = np.array([blocks[1, 0, 0, 0, 0], blocks[0, 1, 0, 0, 1],
                       blocks[0, 0, 1, 0, 2]]) - blocks[0, 0, 0, 0]
    np.testing.assert_array_equal(reach, [1, 1, 1])
    np.testing.assert_array_equal(stride, [2, 2, 2])
    speed = reach * stride * SAMPLE_M / DT_S
    manifest = json.loads((ROOT / 'wave/blind/design.json').read_text())
    rows = []
    for key in blind.KEYS:
        q = blind.shot(key)
        assert q.ids.shape == (80, 96, 96)
        vp, eps = q.table[q.ids, 0], q.table[q.ids, 3]
        vh = vp * np.sqrt(1 + 2 * eps)
        _, peak = blind.wave_limits(q.table[np.unique(q.ids)])
        np.testing.assert_allclose(peak, manifest[key]['fast'], atol=.01)
        rows.append(dict(case=key, limit_m_per_s=float(speed[0]),
                         max_vertical_m_per_s=float(vp.max()), max_horizontal_m_per_s=float(vh.max()),
                         vertical_pct=100*float((vp > speed[0]).mean()),
                         horizontal_pct=100*float((vh > speed[2]).mean())))
    return rows


if __name__ == '__main__':
    import csv
    data = audit()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
