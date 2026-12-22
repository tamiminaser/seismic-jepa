"""Source-conditioned spatial decoding in a fixed latent time basis."""
from features import *
from kernel import SourceKernel,orbit,vector,GROUP

def resample(x,t):
    index=np.floor(t).astype(int)[:,None]+np.arange(-7,9)
    d=t[:,None]-index
    weight=np.sinc(d)*np.sinc(d/8)
    weight/=weight.sum(1,keepdims=True)
    return np.einsum('ti,ti...->t...',weight*((index>=0)&(index<len(x))),x[np.clip(index,0,len(x)-1)])

class Library:
    def __init__(self,folder=OUT,count=None):
        self.modes=None
        if count is not None:
            from bank import design,WORK
            self.design=list(design())[:count]
            files=[np.load(WORK/(d['key']+'-v2.npz')) for d in self.design]
            self.coef=[np.stack([z[str(k)].astype('f').view('complex64') for z in files]) for k in range(K)]
            line=np.stack([z['line'] for z in files],axis=1)
            for z in files:z.close()
            self.radial=np.stack([np.load(WORK/f'radial{a}.npy') if a<count else np.load(WORK/'radial0.npy')
                                  for a in [0,28,40]])
        else:
            from archive import load
            self.design,self.coef,line,self.radial,self.modes=load(folder)
        self.samples=orbit(self.design)
        self.kernel=SourceKernel(self.samples,FREQ)
        self.n=len(self.design)
        self.line=np.stack([line[:,:,:,int(y>0),::x,int(swap)] for swap,x,y in GROUP],axis=1)
        self.proj=np.load(folder/'coordinates.npz')['projection']
        self.synth=np.fft.rfft(self.proj,axis=1)[:,:K].conj().astype('complex64')*(2./N)
        self.synth[:,0]*=.5

    def condition(self,queries,**kw):
        kernel=SourceKernel(self.samples,FREQ,**kw) if kw else self.kernel
        return kernel([vector(q) for q in queries]).astype('f')

    def readout(self,q,w):
        w=w.reshape(K,8,self.n)
        line=np.einsum('kgn,kgnix->kix',w,self.line).reshape(K,-1)
        coeff=np.empty((K,39*48*48*3),'complex64')
        for k,C in enumerate(self.coef):
            a=np.einsum('gn,nzyxc->gzyxc',w[k],C)
            y=sum(decode_code(v,k,*g) for v,g in zip(a,GROUP))
            coeff[k]=expand(y,k,self.modes).ravel()
        # Quadratic interpolation of the local polynomial coefficients.
        r=(vector(q)[-1]-3050)/250
        radial=(1-r*r)*self.radial[0]+.5*r*(r+1)*self.radial[1]+.5*r*(r-1)*self.radial[2]
        direct=local(self.proj.astype('f')@radial,points(),q.xyz_m,q.f).reshape(len(self.proj),-1)
        decoder=(self.synth@coeff).real.copy()+direct
        return decoder,(self.synth@line).real.copy()

class Recurrent:
    def __init__(self,arm='jepa',folder=OUT,seed=17):
        with np.load(folder/f'{arm}30_{seed}.npz') as dat:
            self.A,self.B,self.D=(dat[m] for m in 'ABD')

    def step(self,h,u):
        return h@self.A+u@self.B

    def code(self,q,n=70):
        if np.any(q.M) or not np.all(q.ids==q.ids.flat[0]):
            raise ValueError('Expected a homogeneous solid with force excitation')
        vp,vs,rho,*anis=q.table[q.ids.flat[0]]
        if any(anis) or vp**2<=4*vs**2/3 or min(vp,vs,q.hz,rho,n)<=0:raise ValueError('Expected stable isotropic material')
        c=vs/1700
        t=(np.arange(n)-19)*c+19
        size=int(np.ceil(t[-1]))+1+(8 if c!=1 else 0)
        a=(np.pi*q.hz/c*(np.arange(size*4)*.01-.8))**2
        inputs=((1-2*a)*np.exp(-a)).reshape(size,4)
        z=np.zeros(len(self.A))
        codes=[]
        for u in inputs:
            z=self.step(z,u)
            codes.append(z)
        return (np.stack(codes)@self.D*(2300/(rho*c*c))).astype('f'),t,c

    def predict(self,q,decoder,n=70):
        z,t,c=self.code(q,n)
        D,L=decoder
        v=((z if c==1 else resample(z,t).astype('f'))@D).reshape(n,39,48,48,3)
        l=(z@L).reshape(-1,96)
        if c!=1:l=resample(l,(np.arange(2*n)-39)*c+39).astype('f')
        return v,l
