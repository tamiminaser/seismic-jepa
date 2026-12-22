"""Record the exact forecast files and evaluation plan before scoring."""
from pathlib import Path
import json
from hashlib import file_digest
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
LOCK=OUT/'manifest.json'

def snapshot():
    names=['PROTOCOL.md','cases_mobile.py','kernel.py','decoder.py','features.py','archive.py',
           'radial.py','training.cpp','bank.py','pack.py','temporal.py','../recurrent/fit.py']
    weights=['coordinates','features10','features15','features19','decoder']
    weights.extend(f'{m}30_{s}' for m in ['jepa','direct','dmd'] for s in ([17] if m=='dmd' else [17,43,83]))
    digest={}
    for name in names+['results/'+k+'.npz' for k in weights]:
        with (HERE/name).open('rb') as f:
            digest[name]=file_digest(f,'sha256').hexdigest()
    return digest

def verify():
    if snapshot()!=json.loads(LOCK.read_text()):
        raise ValueError('Forecast files or protocol differ from recorded versions.')

if __name__=='__main__':
    if sys.argv[1:]==['--record']:
        LOCK.write_text(json.dumps(snapshot(),indent=2)+'\n')
    verify()
    print('Verified protocol, training code and inference files.')
