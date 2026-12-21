"""Verify every VTK point against its rock parameters and create NumPy equivalents."""
from pathlib import Path
import sys,json,numpy as np
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('volumes')
for file in sorted(folder.glob('*.vtk')):
    name,dim=file.stem.split('-')
    n=int(dim)
    rocks=json.loads((folder/(name+'.json')).read_text())['rocks']
    data={}
    with open(file,'rb') as f:
        assert f.readline().startswith(b'# vtk DataFile')
        f.readline()
        assert f.readline().strip()==b'BINARY'
        assert f.readline().strip()==b'DATASET STRUCTURED_POINTS'
        assert list(map(int,f.readline().split()[1:]))==[n,n,n]
        assert f.readline().strip()==b'ORIGIN 0 0 0'
        step=640/(n-1)
        assert list(map(float,f.readline().split()[1:]))==[step]*3
        assert f.readline().strip()==b'POINT_DATA '+str(n**3).encode()
        for k,field in [('rock_id',None),('Vp0_m_s','speed'),('Vs0_m_s','vs'),('epsilon','eps'),('delta','delta'),('gamma','gamma')]:
            assert f.readline().split()==[b'SCALARS',k.encode(),b'float' if field else b'unsigned_char',b'1']
            assert f.readline().strip()==b'LOOKUP_TABLE default'
            x=np.fromfile(f,dtype='>f4' if field else 'u1',count=n**3).reshape(n,n,n)
            if field:
                x=x.astype(np.float32)
                expected=np.array([q[field] for q in rocks],dtype=np.float32)[data['rock_id']]
                assert np.array_equal(x,expected)
            else:
                assert x.min()==0 and x.max()==(9 if name=='basin' else 8)
                if n==49:
                    assert np.bincount(x.ravel(),minlength=10).tolist()==json.loads(Path(__file__).with_name('basin-results.json').read_text())[name]['count']
            data[k]=x
            assert f.read(1)==b'\n'
        assert not f.read()
    np.savez_compressed(file.with_suffix('.npz'),**data,spacing_m=step,axis_order='zyx')
    with np.load(file.with_suffix('.npz')) as a:
        for key,x in data.items():assert np.array_equal(a[key],x)
    print('Verified all six arrays',file.name,n**3)
