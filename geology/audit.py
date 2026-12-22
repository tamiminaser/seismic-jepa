"""Freeze inputs and verify elastic, sampling and separation constraints without FD."""
from collections import Counter
from pathlib import Path
import hashlib,csv,io,argparse
import numpy as np
from geology import roster as r

def digest(q):
    h=hashlib.sha256()
    for a in [q.ids,q.table,np.array(q.xyz_m),np.array(q.hz),q.f,q.M]:
        h.update(np.asarray(a,dtype='u1' if a is q.ids else '<f8').tobytes())
    return h.hexdigest()

def build():
    maps={};rows=[];test=set();train=set()
    for k in r.ALL:
        v=r.shot(k);i=r.shot(k+'i')
        assert not i.table[:,3:].any() and np.array_equal(i.table[:,:3],v.table[:,:3])
        for name in ['ids','xyz_m','f','M','hz']:
            np.testing.assert_array_equal(getattr(v,name),getattr(i,name))
        ids=v.ids
        assert ids.shape==(80,96,96) and ids.dtype==np.uint8
        used=np.unique(ids)
        assert len(used)>1 and v.table[used,3:].any()
        changes=(ids[1:]!=ids[:-1])
        assert changes.any() and np.any(np.diff(v.table[ids,0]*v.table[ids,2],axis=0)!=0)
        sig=hashlib.sha256(ids).hexdigest()
        maps.setdefault(sig,[]).append(k)
        if r.role(k)=='train':train.add(sig)
        if r.role(k)=='test':test.add(sig)
        for q in [v,i]:
            lo,hi=r.c.wave_limits(q.table[used])
            ratio=lo/(2.78*32*q.hz); cfl=hi*.0025/32*np.sqrt(3)*7/6
            assert ratio>=6 and cfl<1
            assert np.any(q.f) or np.any(q.M)
            assert np.allclose(q.M,q.M.T)
            kind='force' if np.any(q.f) else 'radial' if np.trace(q.M)>1 else 'double couple'
            rows.append(dict(case=q.name,split=r.role(q.name),family=r.family(k),material='VTI' if q is v else 'ISO',
                 map_id=maps[sig][0],rock_classes=len(used),vertical_contacts=int(changes.sum()),
                 x_m=q.xyz_m[0],y_m=q.xyz_m[1],depth_m=q.xyz_m[2],peak_hz=q.hz,source=kind,
                 ppw=round(ratio,5),courant_screen=round(cfl,5),input_sha256=digest(q),map_sha256=sig))
    assert not test&train
    assert len(rows)==168 and len(maps)==69
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    for cat in ['train','validation','test','probe','paired']:
        sub=[x for x in rows if x['split']==cat]
        print(cat,len(sub),len(set(x['map_id'] for x in sub)),Counter(x['source'] for x in sub))
    print('Minimum points per design wavelength',min(x['ppw'] for x in rows),'Maximum screened Courant',max(x['courant_screen'] for x in rows))
    return buf.getvalue()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    manifest=Path(__file__).with_name('manifest.csv')
    if p.parse_args().write:manifest.write_text(build())
    elif manifest.read_text()!=build():raise ValueError('Roster mismatch')
