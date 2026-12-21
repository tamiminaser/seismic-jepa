"""Rebuild the six-product transfer from its interpolation constraints and check every extremum."""
import json,subprocess
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
q=np.array(json.loads(subprocess.check_output(['node','-p',"JSON.stringify(require('./latent').shortPolynomial())"],cwd=root)))
# Exact transfer on the 1 ms FD recurrence. Eighth and seventh degree
# terms cancel by construction. The roots were chosen by checking the
# interval [0, 1.31], with band matching at .016 and no wavefield labels.
P=np.polynomial.Polynomial
t=np.polynomial.Chebyshev.basis(8).convert(kind=P)(P([1,-.5]))*2
roots=[0,0,.016,.26,.38,.55,1.142]
p=(t-P.fromroots([*roots,16-sum(roots)])).coef
assert np.allclose(p[7:],0,atol=1e-12)
p=p[:7]
w0,w1,w2=json.loads((root/'temporal.json').read_text())[3:]
p[1]=-64*w0**2
x=.016
p[2]+=(2*np.cos(8*np.sqrt(x)*(w0+w1*x+w2*x*x))-P(p)(x))/x**2
assert np.allclose(p,q,rtol=0,atol=2e-10)
poly=P(q)
pts=[0.,*[z.real for z in poly.deriv().roots() if abs(z.imag)<1e-10 and 0<z.real<1.31],1.31]
assert len(pts)==5 and poly(0)==2 and all(abs(poly(y))<1.9999 for y in pts[1:])
for y in pts: print(f'{y:.10f}    {poly(y):.10f}')
