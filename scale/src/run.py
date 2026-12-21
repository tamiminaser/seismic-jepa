import hashlib
import json
import sys,time,subprocess as sp,os
from earth import *
work=ROOT.parent/'.runs'

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gram_record(folder, basis_hash):
    """Bind cached regression statistics to the actual encoder and shot inputs."""
    return dict(key=folder.name, basis_sha256=basis_hash, gram_sha256=sha256(folder/'gram.txt'),
                case_sha256=sha256(folder/'case.txt'), rock_sha256=sha256(folder/'rock.bin'))


def run(key,mode,r=1,exe='runner',extra=()):
    if key not in SHOTS: raise ValueError(f'Unknown shot {key}')
    if mode not in ('train','gram','ref','time','fixed','zero','learned'):
        raise ValueError(f'Unknown task {mode}')
    if r!=1 and not (r==2 and mode=='ref'):
        raise ValueError('Only direct reference simulations support the refined mesh')
    folder=work/(key+('time' if mode=='time' else 'fine' if r>1 else ''))
    if mode in ['ref','time','train']: prepare(folder,key,r)
    print(key,mode,r,time.strftime('%H:%M:%S'),flush=True)
    if mode in ['learned','gram','fixed','zero']:
        extra=[str(ROOT/'results/basis.bin')]
        if mode=='learned':extra.append(str(ROOT/'results/weights.txt'))
    if mode=='gram':
        basis_hash=sha256(ROOT/'results/basis.bin')
    sp.run([str(work/exe),mode,*extra],cwd=folder,check=True)
    if mode=='gram':
        if basis_hash!=sha256(ROOT/'results/basis.bin'):
            raise RuntimeError('POD factors changed during Gram calculation. Repeat this shot.')
        record=gram_record(folder,basis_hash)
        (folder/'gram.inputs.json').write_text(json.dumps(record,indent=2)+'\n')
if __name__=='__main__':
    if len(sys.argv)<3:
        sys.exit('Usage: run.py train|gram|ref|time|fixed|zero|learned ID [ID ...]')
    for key in sys.argv[2:]:
        run(key.removesuffix('+'),sys.argv[1],1+key.endswith('+'),os.getenv('EXE','runner'))
