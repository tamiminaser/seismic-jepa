"""Small synthetic controls for temporal alignment, signs, aggregation and timing."""
import unittest

import numpy as np

from evaluate import frame_norms
from score import SEEDS, SHOTS, aggregate, assess, replay, summarize, timing


def simple(scale):
    data = {}
    for product, n in (('volume', 100), ('line', 200)):
        ref = np.ones((n, 2))
        pred = ref.copy()
        pred[n*4//5:] *= scale
        data[product] = frame_norms(pred, ref)
    return assess(data)


class Tests(unittest.TestCase):
    def test_replay(self):
        report, rows, profiles = replay()
        self.assertEqual(len(rows), 16)
        self.assertEqual(len(profiles), 20)
        self.assertEqual(report['models']['jepa']['late_joint_passes'], 0)

    def test_late_window_and_polarity(self):
        scores, drift = simple(-1)
        for key in ('volume', 'line'):
            self.assertEqual(scores['late_' + key + '_pct'], 200)
            self.assertAlmostEqual(scores['full_' + key + '_pct'], 200 / np.sqrt(5))
            self.assertEqual(drift[7][key + '_pct'], 0)
            self.assertEqual(drift[8][key + '_pct'], 200)
            self.assertEqual(drift[8]['start_s'], 2.4)
            self.assertAlmostEqual(drift[-1]['cumulative_' + key + '_pct'],
                                   scores['full_' + key + '_pct'])

    def test_per_fit_before_aggregation(self):
        results = dict(zip(SEEDS, (simple(-1), simple(1), simple(3))))
        # Averaging wavefields first would produce a perfect match.
        by_shot, _ = aggregate({q: results for q in SHOTS})
        self.assertAlmostEqual(summarize(by_shot)['median']['late_line_pct'], 400/3)
        with self.assertRaises(ValueError):
            aggregate({q: {17: simple(1)} for q in SHOTS})

    def test_perfect_and_nonfinite(self):
        scores, _ = simple(1)
        self.assertIsNone(scores['late_volume_residual_share_pct'])
        self.assertEqual(scores['full_volume_pct'], 0)
        with self.assertRaises(ValueError):
            simple(np.nan)

    def test_timing_median(self):
        runs = dict(fd=[12], candidate=[dict(seconds=t, initialize=t/2, forecast=t/2)
                                        for t in (1, 2, 10)])
        self.assertEqual(timing(runs, 'candidate')['fd_over_warm'], 6)
        runs['candidate'][0]['forecast'] = 9
        with self.assertRaises(AssertionError):
            timing(runs, 'candidate')


if __name__ == '__main__':
    unittest.main()
