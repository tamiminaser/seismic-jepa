"""Learn a stable, driven latent recurrence from a single Gaussian calibration.

Rows correspond to consecutive calibration frames. Training uses only probe
arrays. The Ricker wavelet is specified *after* fitting. No spatial operations
are performed inside the online recurrence.
"""
import numpy as np

DT=.020
SIGMA=.080
N=165  # -0.48 through 2.80 s
NT=140
SHIFT=24
M=48*48*39*3
T=np.arange(-24,141)*DT
FORCE=np.arange(-40,41)*DT

def drive(hz, delay=0.):
    """Gaussian expansion of an ideal unit-peak Ricker wavelet, sampled at 20 ms."""
    sr=1/(np.sqrt(2)*np.pi*hz)
    if not (1.6<=hz<=1.8):
        raise ValueError('Tested Ricker band is 1.6–1.8 Hz')
    s=np.sqrt(sr*sr-SIGMA*SIGMA)
    x=(FORCE-delay)/s
    return DT/(np.sqrt(2*np.pi)*SIGMA)*(sr/s)**3*(1-x*x)*np.exp(-.5*x*x)

def taps(w, stride=1):
    """Independent direct convolution, as a batch of finite response weights."""
    index=np.arange(1,NT+1)[stride-1::stride,None]+SHIFT-np.arange(N)
    return np.where((index>=0)&(index<len(w)),w[index.clip(0,len(w)-1)],0)

def statistics(vol,line):
    if vol.shape != (N,M) or line.shape!=(N,96):
        raise ValueError('Invalid probe geometry')
    # Reduce a time-time Gram in double precision without a second survey-sized copy.
    gram=np.zeros((N,N))
    for j in range(0,M,16384):
        q=vol[:,j:j+16384].astype(float)
        gram+=q@q.T
    q=line.astype(float)
    return gram,q@q.T

def subspace(grams,lookahead=0,trace_weight=.5,taper=0):
    """Stationary time embeddings of consecutive future response windows."""
    a,b=grams
    g=(1-trace_weight)*a/np.trace(a)+trace_weight*b/np.trace(b)
    if taper:
        window=(1+np.cos(np.pi*np.clip((T.max()-T)/taper,0,1)))*.5
        g=g*np.outer(1-window,1-window)
    k=g.copy()
    for i in range(1,lookahead+1):
        k[:-i,:-i]+=g[i:,i:]
    eig,v=np.linalg.eigh(k)
    return np.ascontiguousarray(v[:,::-1]),eig[::-1]

def operator(v):
    """Least squares for the next whitened embedding, terminal target zero."""
    return v[1:].T@v[:-1], v[0].copy()

def roll(a,b,w):
    """Zero state, known drive. Return 140 states, t = -0.78 through 2.00 s."""
    z=np.zeros_like(b)
    result=np.empty((NT,len(z)),dtype=z.dtype)
    for i in range(N):
        z=a@z
        if i<len(w):z+=w[i]*b
        if i>SHIFT:result[i-SHIFT-1]=z
    return result

def relative(x,y):
    a=x.astype(np.float64)
    b=y.astype(np.float64)
    return float(np.sqrt(np.sum((a-b)**2)/np.sum(b*b)))
