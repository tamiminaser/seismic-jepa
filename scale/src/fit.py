"""Solve the normalized latent objective. Keep the previous 0.01 penalty fixed."""
from run import *
def fit(keys):
    samples=np.stack([np.loadtxt(work/key/'gram.txt').reshape(4,9,9) for key in keys])
    G=samples.mean(axis=(0,1))
    A=G[1:,1:]
    beta=.01*np.trace(A)/8
    w=np.linalg.solve(A+np.eye(8)*beta,-G[1:,0])
    def err(theta):
        v=np.r_[1.,theta]
        return float(np.sqrt(v@G@v))
    record=dict(keys=keys,weights=w.tolist(),ridge=beta,relative_penalty=.01,
                zero=err(w*0),fixed=err(w*0+1),learned=err(w),condition=np.linalg.cond(A))
    print(record)
    out=ROOT/'results'
    np.save(out/'gram.npy',samples)
    (out/'fit.json').write_text(json.dumps(record,indent=2)+'\n')
    np.savetxt(out/'weights.txt',w)
if __name__=='__main__':fit(sys.argv[1:] or [k for k in SHOTS if k.startswith('T')])
