"""Reproduce complete predictions in a checkout without simulation outputs."""
from graph import load,predict,torch,np,OUT,SHAPE
from bank import shot
from replica import shot as second

def smoke():
    for k,a,f,generator in [('F1','jepa17','observations',shot),('G8','direct43','replication',second),
                             ('G3','fixed83','replication',second)]:
        s=generator(k)
        model=load(a[:-2],int(a[-2:]))
        u,b=predict(model,s),predict(model,s,True)
        assert u.shape==SHAPE and b.shape==(140,96)
        assert np.isfinite(u).all() and np.isfinite(b).all()
        prefix=k+'_'+a
        with np.load(OUT/(f+'.npz')) as data:
            np.testing.assert_allclose(data[prefix+'_line'],b,rtol=2.e-4,atol=1.e-5)
            e=np.square(u.astype(float)).sum((1,2,3))
            np.testing.assert_allclose(data[prefix+'_e'][1],e,rtol=2.e-4,atol=1.e-5)
            if prefix+'_slice' in data:
                iy=int(np.rint(s.xyz_m[1]/64))
                np.testing.assert_allclose(data[prefix+'_slice'],u[39,:,iy,:,2],rtol=2.e-4,atol=1.e-5)
        print('Replayed volume energies and receiver samples',k,a)
if __name__=='__main__':smoke()
