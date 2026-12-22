"""Shared deployment path. Direct jump operators and embedding heads are training-only."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=ROOT/'.runs/multiscale'
OUT=HERE/'results'
sys.path.insert(0,str(ROOT/'horizon'))
from dynamics import (Transition, Forecaster, inputs, forecast, WIDTH, N, SEEDS, LAGS,
                      REGIONS, CUT, load, model as previous)

ARMS=('jepa','frozen','plain','free','state','direct','fixed')
BASE={a:(a if a in ('fixed','direct') else 'jepa') for a in ARMS}
LEADS=(1,2,4,8)

def model(arm='jepa',seed=17):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError('Unsupported arm or seed')
    enc=load(BASE[arm],seed).encoders
    return Transition.restore(OUT/f'{arm}_{seed}.npz',enc)
