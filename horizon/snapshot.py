"""Record and verify a fixed experiment and its upstream dependencies."""
import sys
import subprocess
import json
from hashlib import file_digest
from dynamics import OUT,HERE,ROOT,ARMS,SEEDS

PATH=OUT/'lock.json'
def fingerprint():
    names=['PROTOCOL.md','prepare.py','dynamics.py','trajectory.py','fit.py','learn.py','cases_long.py',
           'references.py','score_long.py','replay1c.py','stress.py','timing.py','../exchange/results/manifest.json','../exchange/propagate.py',
           '../exchange/graph.py','../exchange/gather.py','../mobile/decoder.py']
    names += [f'results/{a}_{s}.npz' for a in ARMS for s in SEEDS]
    hashes={}
    for name in names:
        with (HERE/name).open('rb') as f:
            hashes[name]=file_digest(f,'sha256').hexdigest()
    return hashes

def verify():
    subprocess.run([sys.executable,str(ROOT/'exchange/lock.py')],check=True)
    if fingerprint()!=json.loads(PATH.read_text()):
        raise ValueError('Training, inference, model or shot configuration changed')

if __name__=='__main__':
    if sys.argv[1:]==['--record']:
        PATH.write_text(json.dumps(fingerprint(),indent=2)+'\n')
    verify()
    print('Verified 1D forecast dependencies and 27 fitted models.')
