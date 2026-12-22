"""Inventory one recurrent forecast at a time, using the real inference loader.

Run 'python method/inventory.py --check' to verify the tracked report.
No simulation, training data, target wavefield or archived score is used.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT / 'engine' if (ROOT / 'engine').is_dir() else ROOT
sys.path.insert(0, str(ENGINE / 'multiscale'))
from paths_e import CUT, LEADS, SEEDS, Forecaster, model
from blocks import DIM, GRID, N, NT, SZ, geometry, pack
from graph import DIRS, LINKS, REGIONS, WIDTH, degree

TARGET = HERE / 'inventory.json'
REGION_NAMES = ('middle', 'top', 'base', 'middle_side', 'top_side', 'base_side')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def topology():
    xyz = geometry().T
    check(np.array_equal(xyz, np.indices(GRID).reshape(3, -1).T), 'node order')
    adjacency = np.zeros((N, N), dtype=bool)
    edges = {1: 0, 2: 0, 3: 0}
    for d, senders in zip(DIRS, LINKS, strict=True):
        source = xyz + d
        inside = np.all((source >= 0) & (source < GRID), axis=1)
        check(np.array_equal(senders[~inside], np.full((~inside).sum(), N)), 'padding')
        check(np.array_equal(xyz[senders[inside]], source[inside]), 'neighbor index')
        adjacency[inside, senders[inside]] = True
        edges[degree(d)] += int(inside.sum())
    check(np.array_equal(adjacency, adjacency.T) and not np.trace(adjacency), 'graph symmetry')
    check(adjacency.sum() == sum(edges.values()), 'duplicate edge')
    np.testing.assert_array_equal(np.sort(np.concatenate(REGIONS)), np.arange(N))
    degrees, counts = np.unique(adjacency.sum(1), return_counts=True)
    return {
        'block_grid_zyx': GRID, 'nodes': N, 'ordered_edges': sum(edges.values()),
        'unordered_edges': sum(edges.values()) // 2,
        'ordered_face_edge_corner': list(edges.values()),
        'nodes_by_neighbor_count': dict(zip(map(str, degrees), map(int, counts))),
    }


def test_packing():
    # One distinct integer per spatial site detects gaps, extra overlap and padding.
    real = (39, 48, 48)
    indices = np.arange(np.prod(real)).reshape(real)
    u = np.broadcast_to(indices[None, ..., None], (NT, *real, 3))
    patches = pack(u).reshape(N, NT, *SZ, 3)[:, 0, ..., 0]
    expected = np.pad(indices, ((0, 1), (0, 0), (0, 0)), mode='edge')
    for patch, start in zip(patches, geometry().T * SZ, strict=True):
        key = tuple(slice(a, a+b) for a, b in zip(start, SZ))
        np.testing.assert_array_equal(patch, expected[key])
    return {
        'frame_shape_zyxc': [*real, 3], 'sites': indices.size,
        'sites_after_deepest_plane_repeat': expected.size, 'block_shape_tzyxc': [NT, *SZ, 3],
        'pod_input': DIM, 'pod_output': WIDTH, 'current_scalars': WIDTH*N,
        'frame_scalars': indices.size*3,
    }


def graph(net):
    # Directly check direction sharing and whether each regional input can be reached.
    enc = net.encoders
    check(len({a.tobytes() for a in enc}) == len(DIRS), 'repeated direction map')
    check(len({w.tobytes() for w in net.weights}) == len(REGIONS), 'repeated transition')
    widths = [a.shape[1] for a in enc]
    check(widths == [112]*6 + [24]*20, 'direction widths')
    past = sum(w for _, w, _ in net.lags)
    check(net.faces == WIDTH + sum(widths[:6]), 'speed features')
    # Missing senders produce zero features. The self and face speed terms
    # duplicate the same support, though their transition weights are distinct.
    sender = np.column_stack([ids < N for ids in LINKS])
    context = np.column_stack([np.ones((N, WIDTH), bool), np.repeat(sender, widths, axis=1)])
    support = np.column_stack([context, np.ones((N, past), bool), context[:, :net.faces]])
    rng = np.random.default_rng(621)
    h = [rng.normal(size=(N, WIDTH)).astype('f') for _ in range(net.depth+1)]
    features = net.features(h, .73)
    check(features.shape == support.shape and not features[~support].any(), 'zero padding')
    np.testing.assert_allclose(features[:, -net.faces:], .73*net.speed*features[:, :net.faces])
    regions = []
    for name, nodes, w in zip(REGION_NAMES, REGIONS, net.weights, strict=True):
        possible = np.any(support[nodes], axis=0)
        check(w.shape == (support.shape[1], WIDTH), 'transition dimensions')
        np.testing.assert_array_equal(np.any(features[nodes] != 0, axis=0), possible)
        np.testing.assert_array_equal(np.any(w != 0, axis=1), possible)
        rows = int(possible.sum())
        regions.append(dict(region=name, nodes=len(nodes), possible_rows=rows,
                            unused_rows=len(possible)-rows, possible_entries=rows*WIDTH))
    m = sum(a.size for a in enc)
    t = sum(w.size for w in net.weights)
    useful = sum(a['possible_entries'] for a in regions)
    return {
        'current_width': WIDTH, 'message_width': sum(widths), 'delay_width': past,
        'speed_width': net.faces, 'speed_coefficient': net.speed,
        'delay_taps_lag_width_scale': net.lags, 'delayed_reads_per_update': past*N,
        'initial_states': net.depth+1, 'initial_history_scalars': (net.depth+1)*N*WIDTH,
        'distinct_initial_frames': NT+net.depth*(NT//2), 'prefix_frames': CUT,
        'transition_shape': net.weights[0].shape, 'regions': regions,
        'direction_maps': len(enc), 'direction_entries': m, 'transition_entries': t,
        'reachable_transition_entries': useful, 'graph_entries_dense': t+m,
        'graph_entries_reachable': useful+m,
    }


def inventory():
    run = 'mobile/results/'
    files = [run + x for x in ('coordinates.npz', 'dmd30_17.npz', 'decoder.npz',
                                'features10.npz', 'features15.npz', 'features19.npz')]
    files.extend(['exchange/results/basis.npy', 'exchange/results/gather.npz'])
    f = Forecaster()
    lib, dmd = f.lib, f.start
    np.testing.assert_array_equal(dmd.D, np.eye(30, 36))
    check(f.basis.shape == (DIM, WIDTH), 'POD basis')
    check(len(lib.design) == 52 and lib.samples.shape == (416, 7), 'source bank')
    with np.load(ENGINE / files[2], allow_pickle=False) as data:
        line = data['line']
        scales = data['scales']
    # Each real and imaginary component is archived in two byte planes.
    byte_planes = 0
    for name in files[3:6]:
        with np.load(ENGINE / name, allow_pickle=False) as data:
            byte_planes += sum(data[k].nbytes for k in data if k.startswith('c'))
    complex_coeff = sum(a.size for a in lib.coef)
    check(byte_planes == 2*2*complex_coeff, 'quantized residual bank')
    with np.load(ENGINE / files[7], allow_pickle=False) as data:
        receiver = data['weights']
    np.testing.assert_array_equal(np.count_nonzero(receiver, axis=0), np.full(96, 60))
    shared = {
        'dmdc_A_shape': dmd.A.shape, 'dmdc_B_shape': dmd.B.shape,
        'dmdc_fitted_entries': dmd.A.size + dmd.B.size, 'selector_shape': dmd.D.shape,
        'projection_shape': lib.proj.shape, 'projection_rank': int(np.linalg.matrix_rank(lib.proj)),
        'bank_runs': len(lib.design), 'symmetry_expanded_sources': len(lib.samples),
        'frequency_bins': len(lib.coef), 'volume_complex_entries': complex_coeff,
        'volume_int16_components': 2*complex_coeff, 'quantization_scales': scales.size,
        'fixed_spatial_mode_entries': sum(a.size for a in lib.modes.values()),
        'line_complex_shape': line.shape, 'line_complex_entries': line.size,
        'radial_table_shape': lib.radial.shape, 'radial_entries': lib.radial.size,
        'pod_shape': f.basis.shape, 'pod_entries': f.basis.size,
        'receiver_shape': receiver.shape, 'receiver_matrix_entries': receiver.size,
        'receiver_fitted_entries': int(np.count_nonzero(receiver)),
    }
    seeds = {}
    common = None
    for seed in SEEDS:
        net = model('jepa', seed)
        g = graph(net)
        if common is not None:
            check(common == g, 'graph shapes vary by seed')
        common = g
        old = f'exchange/results/jepa_{seed}.npz'
        new = f'multiscale/results/jepa_{seed}.npz'
        heads = f'multiscale/results/jepa_{seed}_heads.npz'
        with np.load(ENGINE / old, allow_pickle=False) as upstream:
            discarded = sum(upstream[k].size for k in upstream if k.startswith('w'))
        with np.load(ENGINE / heads, allow_pickle=False) as data:
            online, teacher = data['online'], data['teacher']
        check(online.shape == teacher.shape == (len(LEADS), 32, 16), 'auxiliary heads')
        sizes = {path: (ENGINE / path).stat().st_size for path in files + [old, new]}
        seeds[str(seed)] = {
            'nonzero_graph_entries': sum(int(np.count_nonzero(a)) for a in net.encoders+net.weights),
            'unused_upstream_transition_entries': discarded,
            'training_only_online_entries': online.size, 'training_only_ema_entries': teacher.size,
            'forecast_files_bytes': sizes, 'forecast_total_file_bytes': sum(sizes.values()),
        }
    return dict(topology=topology(), packing=test_packing(), graph=common, shared=shared, seeds=seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='compare against the tracked inventory')
    mode.add_argument('--write', action='store_true', help='regenerate the tracked inventory')
    args = parser.parse_args()
    result = inventory()
    serialized = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.check:
        if json.loads(TARGET.read_text()) != json.loads(serialized):
            raise SystemExit('Stored inventory differs. Inspect python method/inventory.py before updating.')
        g = result['graph']
        print(f"Verified all three JEPA seeds, {N} nodes, {result['topology']['ordered_edges']:,} "
              f"directed links, {g['graph_entries_dense']:,} graph entries "
              f"({g['graph_entries_reachable']:,} structurally reachable).")
    elif args.write:
        TARGET.write_text(serialized)
    else:
        print(serialized, end='')


if __name__ == '__main__':
    main()
