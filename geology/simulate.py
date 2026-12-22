"""Offline reference generator with input validation and resumable per-case writes."""
import argparse,subprocess,hashlib,time,json
from roster import WORK,keys,shot,c,role

def run(k):
    p=WORK/k
    q=shot(k)
    c.prepare(q,p)
    digest=hashlib.sha256(b''.join((p/f).read_bytes() for f in ('rock.bin','case.txt','force.txt'))).hexdigest()
    if (p/'complete.json').exists():
        assert digest==json.loads((p/'complete.json').read_text())['input']
        return
    print(time.strftime('%T'),k,'start',flush=True)
    seconds=float(subprocess.check_output([WORK/'fd','fine','part'],cwd=p))
    for ext,size in [('line',140*96),('vol',70*39*48*48*3)]:
        path=p/('part.'+ext)
        if path.stat().st_size!=4*size:raise ValueError(k)
        path.replace(p/('fine.'+ext))
    (p/'fine.time').write_text(str(seconds)+'\n')
    (p/'complete.json').write_text(json.dumps(dict(input=digest,seconds=seconds,origin='fresh')))
    print(time.strftime('%T'),k,seconds,flush=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('cases',nargs='*')
    args=arg.parse_args()
    for k in args.cases or sorted(keys(),key=lambda k:role(k)!='train'):run(k)
