"""Lightweight checks of the frozen packet-graph comparison."""
import json
import unittest

import numpy as np
from compare import ARMS, SEEDS, HERE, error, exposure, norms, scores, summarize


class PacketScores(unittest.TestCase):
    def test_signed_residual(self):
        # Reversal of polarity doubles the signed residual norm.
        ref = np.linspace(-1, 1, 70*6).reshape(70, 2, 3)
        self.assertAlmostEqual(error(norms(ref, -ref)), 200.)
        with self.assertRaises(ValueError):
            norms(ref, np.full_like(ref, np.nan))

    def test_late_window(self):
        for count, first in [(70, 50), (140, 100)]:
            ref = np.ones((count, 4))
            pred = ref.copy()
            pred[:first] *= 3
            residuals = norms(ref, pred)
            self.assertAlmostEqual(error(residuals, first), 0.)
            self.assertAlmostEqual(error(residuals), 200*np.sqrt(first/count))

    def test_split(self):
        self.assertEqual(exposure('X04'), 'train')
        self.assertEqual(exposure('X04i'), 'train-map')
        self.assertEqual(exposure('W3'), 'validation')
        self.assertEqual(exposure('W3i'), 'validation-map')
        self.assertEqual(exposure('X09-lens'), 'train-derivative')
        self.assertEqual(exposure('P2i'), 'probe')
        self.assertEqual(exposure('G2'), 'outside-fit')

    def test_design_and_reference(self):
        rows, meta, host, pending = scores()
        self.assertFalse(set(meta).intersection(pending))
        self.assertEqual(len(rows), len(meta)*len(ARMS)*len(SEEDS))
        summary = summarize(rows, meta, host)
        bases = {f'{letter}{i}' for letter, n in [('N', 3), ('B', 9), ('Y', 3),
                                                   ('F', 8), ('G', 8)]
                 for i in range(1, n+1)}
        for tag, suffix in [('vti', ''), ('iso', 'i')]:
            expected = {k+suffix for k in bases}
            part = summary.get('common_test_'+tag, {'cases': []})
            self.assertEqual(set(part['cases']), expected-set(pending))
            if not expected.intersection(pending):
                self.assertEqual(part['maps'], 25)
        reference = json.loads((HERE/'replication_reference.json').read_text())
        for r in rows:
            originals = reference['fractional_errors'].get(r['case'])
            if originals is None:
                continue
            got = np.array([r['full_3d_pct'], r['full_line_pct']])/100
            np.testing.assert_allclose(got, originals[r['arm']+str(r['seed'])],
                                       atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
