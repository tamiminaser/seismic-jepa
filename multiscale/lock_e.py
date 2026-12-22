"""Record a protocol and frozen forecast models, or verify the manifest."""
import json
import subprocess
import sys
from hashlib import file_digest
from paths_e import OUT,HERE,ROOT,ARMS,SEEDS

PATH=OUT/'lock.json'


def fingerprint():
    files=['PROTOCOL.md','cases_multi.py','references.py','record_fd.py','prior.py',
           'paths_e.py','train_e.py','jumps.py','score_e.py','timing.py','stress_e.py',
           'diagnose_e.py','results/reference.json','results/prior.npz','results/prior.json','../horizon/results/lock.json']
    for arm in ARMS:
        for seed in SEEDS:
            files.append(f'results/{arm}_{seed}.npz')
            if arm in ('jepa','free','frozen'):
                files.append(f'results/{arm}_{seed}_heads.npz')
    hashes={}
    for name in files:
        with (HERE/name).open('rb') as f:
            hashes[name]=file_digest(f,'sha256').hexdigest()
    return hashes


def verify():
    subprocess.run([sys.executable,str(ROOT/'horizon/snapshot.py')],check=True)
    if fingerprint()!=json.loads(PATH.read_text()):
        raise ValueError('Methods, trained parameters or input roster changed')


if __name__=='__main__':
    if sys.argv[1:]==['--record']:
        PATH.write_text(json.dumps(fingerprint(),indent=2)+'\n')
    verify()
    print(f'Verified 1E dependencies, {len(ARMS)*len(SEEDS)} recurrent models and 9 projection archives.')
