"""Verify published coefficients against the original v0.3 cached forecasts."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from model.runtime import assets, probabilities

original=Path(sys.argv[1])
with np.load(original/'venue_features.npz') as cache:
    x=cache['X']
with np.load(original/'v03_extra.npz') as cache:
    a=cache['A']
    sampled=np.flatnonzero(cache['valid'])[::100]
assets_w,*_=assets()
with np.load(original/'v03_predictions.npz') as cache:
    for name, inputs in [('base',x),('full',np.concatenate([x,a],axis=2))]:
        calc=np.array([probabilities(inputs[i],assets_w[f'odds_{name}_global']) for i in sampled])
        np.testing.assert_allclose(calc,cache[f'odds_{name}'][sampled],rtol=1e-11,atol=1e-12)
        print(name,len(sampled),'replayed to original precision')
