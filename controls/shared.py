"""Cross-check signed FD references before tabulating the common test subset."""
import argparse
from contextlib import ExitStack
import sys

import numpy as np

from compare import ARMS, SEEDS, HERE, ROOT, SCRATCH, REF, exposure, error


def case(k, packet, recurrent):
    """Both callables return an array for a named entry of this shot."""
    assert str(recurrent('key')) == k
    read = {
        'packet': lambda a, s, product: packet(f'{a}{s}_{product}'),
        'recurrent': lambda a, s, product: recurrent(f'{a}_{s}_{product[0]}')[:2],
    }
    out = {}
    for product in ('vol', 'line'):
        assert str(packet('fd_'+product)) == str(recurrent(product+'_hash')), k
        reference = packet('jepa17_'+product)[0]
        for loader in read.values():
            for arm in ARMS:
                for seed in SEEDS:
                    np.testing.assert_allclose(loader(arm, seed, product)[0], reference,
                                               atol=0, rtol=1e-12, err_msg=k)
    for method, loader in read.items():
        for arm in ARMS:
            values = []
            for s in SEEDS:
                v, l = loader(arm, s, 'vol'), loader(arm, s, 'line')
                values.append((error(v), error(v, 50), error(l), error(l, 100)))
            sec = float(packet(arm+'_s') if method == 'packet' else recurrent(arm+'_17_sec'))
            assert np.isfinite(sec) and sec > 0
            out[method, arm] = np.r_[np.mean(values, axis=0), sec]
    return out


def tables(data, requested):
    for tag, suffix in [('VTI', ''), ('ISO', 'i')]:
        expected = [k for k in requested if k.endswith('i') == bool(suffix)]
        assert len(expected) == 31
        keys = [k for k in expected if k in data]
        if not keys:
            continue
        print(tag, len(keys), 'of', len(expected), 'common test shots')
        print(' '.join(keys))
        print('Operator     Objective    3D (%)    Late 3D    Line (%)    Late line    Time (s)')
        for op in ('packet', 'recurrent'):
            records = {}
            for arm in ARMS:
                records[arm] = np.stack([data[k][op, arm] for k in keys])
                cols = np.median(records[arm], 0)
                print(f'{op:<13}{arm:<11}' + ''.join(f'{x:11.4f}' for x in cols))
            gains = 100*(1-records['jepa'][:, :4]/records['direct'][:, :4])
            print('Paired JEPA gain (%)    ' + ''.join(f'{x:11.4f}' for x in np.median(gains, 0)))
            print('JEPA wins               ' + ''.join(f'{x:11d}' for x in (gains > 0).sum(0)))
    print('Different training banks and timing conditions. Only within-operator contrasts'
          ' compare matched training arms.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--scratch', action='store_true',
                     help='Use local per-shot records, clearly labeling any partial table.')
    args = cli.parse_args()
    data = {}
    if args.scratch:
        sys.path.insert(0, str(ROOT))
        from geology import roster
        roster_keys = roster.keys()
        wanted = [k for k in roster_keys if roster.role(k) == 'test'
                  and exposure(k) == 'outside-fit']
        for k in roster_keys:
            p = SCRATCH/f'{k}.npz'
            r = REF/k/'scored.npz'
            if p.is_file() and r.is_file():
                with np.load(p, allow_pickle=False) as a, np.load(r, allow_pickle=False) as b:
                    data[k] = case(k, a.__getitem__, b.__getitem__)
        if len(data) < len(roster_keys):
            print('Partial scratch replay. Outstanding pairs:', len(roster_keys)-len(data))
    else:
        with ExitStack() as stack:
            a = stack.enter_context(np.load(HERE/'observations.npz', allow_pickle=False))
            b = stack.enter_context(np.load(ROOT/'results/measurements.npz', allow_pickle=False))
            if len(a['pending']):
                raise ValueError('Packet record incomplete. Use --scratch for partial diagnostics.')
            wanted = []
            keys = a['keys'].tolist()
            assert set(keys) == {s[:-5] for s in b.files if s.endswith('__key')}
            for k in keys:
                def read_packet(field):
                    return a[k+'_'+field]
                def read_recurrent(field):
                    return b[k+'__'+field]
                assert str(read_packet('split')) == str(read_recurrent('role')), k
                if str(read_recurrent('role')) == 'test' and exposure(k) == 'outside-fit':
                    wanted.append(k)
                data[k] = case(k, read_packet, read_recurrent)
    print('Verified FD volume and line digests and sample norms on', len(data), 'paired inputs.')
    tables(data, wanted)


if __name__ == '__main__':
    main()
