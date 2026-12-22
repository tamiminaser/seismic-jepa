"""Preserve raw reference digests without committing 1.6 GB of transient data."""
import argparse
import json
from pathlib import Path
from cases_multi import TEST
from references import generate, check_roster

def summary():
    check_roster()
    rows = {}
    for k in TEST:
        info = generate(k, check=True)
        rows[k] = {item:info[item] for item in ('source','files')}
    return rows

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true')
    path = Path(__file__).parent/'results'/'reference.json'
    args = p.parse_args()
    rows = summary()
    if args.build:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(rows,indent=2)+'\n')
    if json.loads(path.read_text()) != rows:
        raise ValueError('Reference hashes differ. Check compiler, platform and shot inputs.')
    print('All raw reference files match the saved digests.')
