"""Select genuinely new checkpoint rotation cases for an expanded review."""

import argparse, csv, json
from pathlib import Path
from real_roles import roles
from plans import rows


def main(args):
    checked = {
        (r["mode"], r["key"], json.dumps(r["spec"], sort_keys=True))
        for r in rows(args.existing)
    }
    pending = {"graph": {}, "eager": {}}
    with args.evidence.open() as f:
        for r in csv.DictReader(f):
            if r["source"] != "vllm" or r["status"] != "selected":
                continue
            sid = int(r["id"])
            if (
                sid not in roles
                or tuple(int(r[q]) for q in ("n", "k", "stride")) != roles[sid][:3]
            ):
                continue
            key = r["key"]
            mode = r["mode"]
            spec = json.loads(r["spec"])
            if (mode, key, json.dumps(spec, sort_keys=True)) not in checked:
                pending[mode][key] = spec
    args.folder.mkdir(exist_ok=True, parents=True)
    for mode, cfgs in pending.items():
        path = args.folder / ("eager_routes.json" if mode == "eager" else "routes.json")
        path.write_text(json.dumps(cfgs, sort_keys=True, indent=2) + "\n")
        print(mode, len(cfgs), "additional rotation cases")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("existing", nargs="+")
    main(p.parse_args())
