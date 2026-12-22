"""Export a standalone explorer from a checkout using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
START = '<script id="experiment" type="application/json">'
FILES = '<!-- start recordings -->'
END = '<!-- end recordings -->'


def read(path):
    page = path.read_text(encoding="utf-8")
    meta = json.loads(page.split(START)[1].split("</script>")[0])
    return page, meta


def records(path, page, meta):
    """Validate bundle checksums, group membership and the complete shot index."""
    seen = set()
    for group, name in enumerate(meta["groups"] or [None]):
        if name:
            if not re.fullmatch(r"traces-\d+-[a-f0-9]{12}\.js", name):
                raise ValueError("Unexpected recording filename")
            text = (path.parent/name).read_text(encoding="ascii")
            digest = hashlib.sha256(text.encode("ascii")).hexdigest()[:12]
            if name != f"traces-{group}-{digest}.js" or len(text) > 10_000_000:
                raise ValueError(f"Invalid bundle {name}")
        else:
            text = page.split(FILES)[1].split(END)[0]
        for m in re.finditer(r'records\["([a-zA-Z0-9-]+)"\]="([a-zA-Z0-9+/=]+)";', text):
            key = m[1]
            if key in seen or meta["shots"][key]["group"] != group:
                raise ValueError(f"Unexpected shot {key}")
            seen.add(key)
            yield key, m[2]
    if not seen or seen != meta["shots"].keys():
        raise ValueError("Incomplete recording")


def export(source, cases, dest):
    page, meta = read(source)
    names = cases or list(meta["shots"])
    if len(set(names)) != len(names) or set(names).difference(meta["shots"]):
        raise ValueError("Choose distinct recorded shot IDs")
    index = dict(shots={k:dict(meta["shots"][k], group=0) for k in names}, groups=[])
    header = page.split(START)[0] + START
    header += json.dumps(index, allow_nan=False, separators=(',',':'))
    header += "</script>" + page.split(START)[1].split("</script>",1)[1].split(FILES)[0]
    tail = page.split(END,1)[1]
    dest.mkdir(parents=True, exist_ok=True)
    out = dest/"Seismic-Explorer.html"
    partial = out.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8") as f:
        f.write(header+FILES+"\n<script>")
        for key, payload in records(source, page, meta):
            if key in index["shots"]:
                f.write(f'records["{key}"]="{payload}";\n')
        f.write("</script>\n"+END+tail)
    partial.replace(out)
    print(f"{out} · {len(names)} shots · {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", help="Include only these exact case IDs")
    args = p.parse_args()
    output = "selection" if args.cases else "standalone"
    export(HERE/"Seismic-Explorer.html", args.cases, HERE.parent/".runs"/output)
