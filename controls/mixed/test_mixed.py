"""Check analysis conventions without recomputing the original solver trajectories."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from controls.mixed.replay import FIELDS, METHODS, compare, summarize, error, PROBES, TEST


class Sensitivity(unittest.TestCase):
    def test_membership(self):
        self.assertEqual(len(set(TEST)), 49)
        self.assertTrue(set(TEST).isdisjoint(PROBES))
        self.assertEqual(len(PROBES), 4)

    def test_paired_gains(self):
        rows = []
        # Two effects have different reference magnitudes. Form ratios before
        # the median. Count repeated layouts only once in the sensitivity.
        for case, layout, v in [
            ('B1','A',[10.,20.,5.,20.]), ('B4','A',[30.,40.,15.,40.]),
            ('B2','B',[100.,80.,110.,80.])]:
            for method, value in zip(METHODS, v):
                rows.append(dict(case=case, method=method, map_id=layout,
                                 seconds=.1, **dict.fromkeys(FIELDS,value)))
        out = compare(rows)
        self.assertEqual(out['n'], 3)
        self.assertEqual(out['maps'], 2)
        for field in FIELDS:
            self.assertAlmostEqual(out['training_jepa']['median_gain_pct'][field], 50)
            self.assertAlmostEqual(out['training_jepa']['map_gain_pct'][field], 20)
            self.assertEqual(out['training_jepa']['wins'][field], 2)
            self.assertEqual(out['training_direct']['wins'][field], 0)
            self.assertAlmostEqual(out['jepa_primary']['median_gain_pct'][field], 25)
            self.assertAlmostEqual(out['jepa_mixed']['median_gain_pct'][field], 62.5)

    def test_time_windows(self):
        for start, count in ((50,70),(100,140)):
            record = np.ones((2,count))
            record[1,:start] = 0
            self.assertAlmostEqual(error(record,start),100)
            self.assertAlmostEqual(error(record),100*np.sqrt((count-start)/count))

    def test_differential(self):
        data = {}
        for key in PROBES:
            data[key+'__key'] = key
            for tag, count in (('probe',70),('receiver',140)):
                common = np.arange(count, dtype=float)
                signal = np.ones(count) if key.startswith('P1') else np.zeros(count)
                for label in ('fd',*METHODS):
                    sign = -1 if label.startswith('mixed') else 1
                    data[key+'__'+label+'_'+tag] = common + sign * signal
        out = summarize([], data, partial=True)
        for case in ('probe_vti','probe_iso'):
            for result in out[case].values():
                self.assertEqual(result['primary_jepa']['error_pct'], 0)
                self.assertAlmostEqual(result['mixed_jepa']['error_pct'], 200)


if __name__ == '__main__':
    unittest.main()
