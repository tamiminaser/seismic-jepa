"""Check that the matched fits use the same time draws and distinct loss switches."""
import json
import numpy as np
from paths_e import BASE,OUT,ARMS,SEEDS,LEADS
from jumps import Projection,RANK


def verify():
    for seed in SEEDS:
        baseline=None
        for arm in ARMS:
            key=OUT/f'{arm}_{seed}'
            log=json.loads(key.with_suffix('.json').read_text())
            start=BASE[arm] if BASE[arm]!='jepa' else 'state'
            if (log['seed'],log['arm'],log['start'])!=(seed,arm,start):
                raise ValueError(f'Unexpected initialization for {key}')
            t=np.array(log['training'])
            if t.shape!=(26,7) or not np.isfinite(t).all() or np.any(t[:,2:]<0):
                raise ValueError(f'Unexpected log for {key}')
            if baseline is None:
                baseline=t[:,:2]
            np.testing.assert_array_equal(t[:,:2],baseline)
            if np.any((t[:,0]<6)|(t[:,0]>11)|(t[:,1]<=t[:,0])|(t[:,1]+8>22)):
                raise ValueError('Anchor falls outside training support')
            if (np.all(t[:,5]==0)) != (arm in ('state','free')):
                raise ValueError(f'Agreement loss mismatch {key}')
            if (np.all(t[:,3:5]==0)) != (arm=='state'):
                raise ValueError(f'Lead supervision mismatch {key}')
            if arm not in ('jepa','free','frozen'):
                continue
            with np.load(str(key)+'_heads.npz') as heads:
                for i,h in enumerate(LEADS):
                    student,teacher=heads['online'][i],heads['teacher'][i]
                    np.testing.assert_allclose(student.T@student,np.eye(RANK),atol=2e-6)
                    initial=Projection(seed+47*h).teacher
                    shift=np.linalg.norm(teacher-initial)/np.linalg.norm(initial)
                    np.testing.assert_allclose(shift,log['shift'][i],rtol=2e-4,atol=3.e-6)
                    if (shift < 3e-6)!=(arm=='frozen') or np.linalg.svd(teacher,compute_uv=False).min()<.95:
                        raise ValueError(f'Teacher movement or conditioning failed at {key}')
    print('Verified time draws, starting models, four loss terms and all projection heads.')


if __name__=='__main__':
    verify()
