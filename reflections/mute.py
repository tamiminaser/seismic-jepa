"""Verify the support of the controlled differential, without any FD input.

Default checks the drivers and static inputs for both member pairs. --weights
also replays deployed forecasts for the isolated and muted controls (seed 17).
"""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geology.roster import shot
from model.graph import POINTS, driver, load, predict, rock, gates


def check_pair(suffix, weights=False):
    keys=['P1'+suffix,'P2'+suffix]
    a,b=map(shot,keys)
    d1,d2=driver(a),driver(b)
    g1,g2=rock(a),rock(b)
    active=(POINTS[:,0]<=4)
    np.testing.assert_array_equal(d1[:,active],d2[:,active])
    np.testing.assert_array_equal(g1[active],g2[active])
    assert np.any(g1[~active]!=g2[~active]) and np.any(d1[:,~active]!=d2[:,~active])
    # A contrast can differ outside the target layers. Contrast enters features
    # only by multiplying a message. In both controls every message is zero.
    _,r1=gates(g1)
    _,r2=gates(g2)
    assert np.any(r1[active]!=r2[active])
    print(keys, int(active.sum()), 'top nodes have identical source inputs and local rock.')
    if not weights:
        return
    for arm in ('mute','isolated'):
        model=load('jepa' if arm=='mute' else arm,17)
        if arm=='isolated':
            assert not np.any(model['enc'])
        ablation='mute' if arm=='mute' else None
        x,u,z=predict(a,model,d1,ablation)
        y,v,w=predict(b,model,d2,ablation)
        if not all(np.isfinite(t).all() for t in (x,y,u,v,z,w)):
            raise ValueError('Nonfinite forecast')
        np.testing.assert_array_equal(z[:,active],w[:,active])
        np.testing.assert_array_equal(x[:,:20],y[:,:20])
        np.testing.assert_array_equal(u,v)
        print(arm,'identical forecasts on 20 upper output planes and 96 receivers.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights',action='store_true')
    args=ap.parse_args()
    for suffix in ('','i'):
        check_pair(suffix,args.weights)
