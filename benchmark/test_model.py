"""No FD data or executable is required. All inputs are layered 3D models."""
import csv
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from dataclasses import replace
import numpy as np
from geology import roster
from geology.axes import coordinates
from model import graph as g
from model.train import TRAIN,SEEDS,ARMS
from predict import validate
from run_study import sums
from benchmark.score import err, ROSTER

class Model(unittest.TestCase):
    def test_partition(self):
        meta=json.loads((g.HERE/'weights/training.json').read_text())
        self.assertEqual(TRAIN,meta['cases'])
        self.assertEqual(len(TRAIN),21)
        self.assertEqual(len(ROSTER),168)
        self.assertTrue(all(ROSTER[k]['material']=='VTI' for k in TRAIN))
        ids={role:{v['map_sha256'] for v in ROSTER.values() if v['split']==role} for role in ['train','test','validation']}
        self.assertEqual(len(ids['test']),43)
        self.assertEqual(len(set.union(*ids.values())),64)
        self.assertEqual(sum(v['split']=='test' for v in ROSTER.values()),98)

    def test_grid(self):
        xyz=coordinates()
        self.assertEqual(tuple(len(xyz[i+'_m']) for i in 'xyz'),(48,48,39))
        np.testing.assert_allclose(xyz['receiver_time_s'][1::2],g.TIMES,atol=2e-7)
        self.assertEqual(np.count_nonzero(xyz['volume_time_s']>1.2),20)
        self.assertEqual(np.count_nonzero(xyz['receiver_time_s']>1.2),40)
        a=np.arange(2*39*48*48*3).reshape(2,39,48,48,3)
        np.testing.assert_array_equal(g.unpack(g.pack(a)),a)

    def test_topology(self):
        i,j=np.where(g.LINK!=g.N)
        self.assertEqual(len(i),7872)
        np.testing.assert_array_equal(g.POINTS[g.LINK[i,j]]-g.POINTS[i],g.DIRS[j])
        np.testing.assert_array_equal(g.LINK[g.LINK[i,j],(j+3)%6],i)
        self.assertEqual((g.LINK[0]!=g.N).sum(),3)

    def test_operators(self):
        for seed in SEEDS:
            for name in ARMS:
                m=g.load(name,seed)
                self.assertEqual(m['transition'].shape,(456,48))
                self.assertEqual(m['enc'].shape,(6,48,12))
                self.assertEqual(sum(y.size for y in m.values()),36097)
                np.testing.assert_allclose(m['basis'].T@m['basis'],np.eye(48),atol=3e-6)
                for e in m['enc']:
                    np.testing.assert_allclose(e.T@e,(name!='isolated')*np.eye(12),atol=1e-6)
                self.assertTrue(all(np.isfinite(y).all() for y in m.values()))

    def test_signed_metrics(self):
        a=np.arange(96,dtype=float).reshape(3,4,8)
        for scale,answer in [(0,100),(-1,200),(1,0)]:
            self.assertAlmostEqual(err(sums(a,a*scale)),answer)

    def test_arbitrary_force(self):
        q=roster.shot('G1i')
        validate(q)
        self.assertFalse(q.table[:,3:].any())
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'source.npz'
            np.savez(path,ids=q.ids,xyz_m=q.xyz_m,materials=q.table,
                     f=q.f,hz=q.hz,M=q.M)
            supplied=roster.c.load_input(path)
            validate(supplied)
            x,y,z=g.predict(supplied,g.load())
        self.assertEqual(x.shape,(70,39,48,48,3))
        self.assertEqual(y.shape,(140,96))
        self.assertEqual(z.shape,(70,1440,48))
        self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
        self.assertTrue(np.all(np.max(abs(x),axis=(0,1,2,3))>0))
        # Prescribed source reversal must reverse displacement in a linear solid.
        a,b,c=g.predict(replace(q,f=-q.f,M=-q.M),g.load())
        for left,right in zip((x,y,z),(a,b,c)):
            np.testing.assert_allclose(left,-right,atol=1.e-6)

    def test_clocks_and_locality(self):
        q=roster.shot('X05')
        iso=roster.shot('X05i')
        buried=roster.shot('X05-lens')
        self.assertTrue(np.array_equal(q.ids,iso.ids))
        drv=g.driver(q)
        self.assertFalse(np.array_equal(drv,g.driver(iso)))
        np.testing.assert_array_equal(drv[:,:432],g.driver(buried)[:,:432])
        a=g.rollout(g.load(),drv,g.rock(q))
        drv[42:]=0
        b=g.rollout(g.load(),drv,g.rock(q))
        np.testing.assert_array_equal(a[:42],b[:42])
        self.assertGreater(np.linalg.norm(a[42:]-b[42:]),0)

if __name__=='__main__':unittest.main()
