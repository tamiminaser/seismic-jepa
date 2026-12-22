"""Identify the templates, source roster, model parameters and protocol used for scoring."""
from pathlib import Path
import json
import sys
from hashlib import file_digest
from blocks import OUT,ROOT
from graph import ARMS, SEEDS

F=OUT/'manifest.json'
def snapshot():
    names=['blocks.py','graph.py','cases_new.py','references.py','prep.py','gather.py',
           'train.py','propagate.py','PROTOCOL.md','results/gather.npz','results/basis.npy',
           '../mobile/results/manifest.json']
    names+=['results/'+a+'_'+str(s)+'.npz' for a in ARMS for s in SEEDS]
    digest={}
    for name in names:
        with (OUT.parent/name).open('rb') as f:
            digest[name]=file_digest(f,'sha256').hexdigest()
    return digest

def verify():
    if snapshot()!=json.loads(F.read_text()):
        raise ValueError('Frozen configuration does not match the published files')
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'mobile/freeze.py')],check=True)

if __name__=='__main__':
    if sys.argv[1:]==['--record']:
        F.write_text(json.dumps(snapshot(),indent=2)+'\n')
    verify()
    print('Verified configuration and all 18 graph models.')
