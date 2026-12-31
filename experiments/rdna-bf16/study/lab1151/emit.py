"""Dump and count static ISA for exact finalist schedules in a fresh process."""

import argparse, csv, os, shutil, re
from collections import Counter
from common import dispatch, RUNS, ROOT, torch, json
from rdna_linear.execute import _COMPILED, _PLANS
from prepare import dims


def main(args):
    directory = RUNS / args.tag
    directory.mkdir(exist_ok=True)
    source = ROOT / args.path
    plan = json.loads(source.read_text())
    rows = []
    for key, sel in plan.items():
        m, n, k, s = dims(key)
        for i, spec in enumerate(sel if isinstance(sel, list) else [sel]):
            title = key.replace("/", "_") + f"-{i}"
            tmp = directory / "dump"
            for prev in tmp.glob("*/*_final_isa.s"):
                prev.unlink()
            _COMPILED.clear()
            _PLANS.clear()
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            w = torch.randn(n, s, dtype=torch.bfloat16, device="cuda")[:, :k]
            y = dispatch(spec)(x, w)
            assert torch.isfinite(y).all()
            paths = sorted(tmp.glob("*/*_final_isa.s"))
            assert paths, (spec, list(tmp.glob("*")))
            for part, p in enumerate(paths):
                f = directory / f"{title}-{part}.s"
                shutil.copyfile(p, f)
                asm = f.read_text()
                inst = Counter(
                    re.findall(
                        r"^\s+((?:v|s|buffer|global|ds|flat|scratch)_\w+)",
                        asm,
                        re.MULTILINE,
                    )
                )

                def num(*prefixes):
                    return sum(v for k, v in inst.items() if k.startswith(prefixes))

                def value(name):
                    a = re.search(r"\." + name + r":?\s+([0-9]+)", asm)
                    return int(a.group(1)) if a else None

                row = dict(
                    key=key,
                    kernel=spec["kernel"],
                    file=f.name,
                    wmma=num("v_wmma"),
                    # A VOPD line can carry a separate dot on each side.
                    dot=len(re.findall(r"\bv_(?:dual_)?dot\w+", asm)),
                    vgpr=value("vgpr_count"),
                    scratch=value("private_segment_fixed_size"),
                    lds=value("group_segment_fixed_size"),
                    loads=num("buffer_load", "global_load"),
                    stores=num("buffer_store", "global_store"),
                    reads=num("ds_load", "ds_read"),
                    writes=num("ds_store", "ds_write"),
                    sync=num("s_barrier"),
                    wait=num("s_wait"),
                    valu=num("v_"),
                    total=sum(inst.values()),
                    spec=json.dumps(spec, sort_keys=True),
                )
                print(
                    title, {k: v for k, v in row.items() if k not in ("spec", "file")}
                )
                rows.append(row)
            del x, w, y
    with (directory / "isa.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("path")
    args = p.parse_args()
    assert os.environ["FLYDSL_DEBUG_DUMP_ASM"] == "1"
    assert (RUNS / args.tag / "dump").resolve() == __import__("pathlib").Path(
        os.environ["FLYDSL_DUMP_DIR"]
    ).resolve()
    with torch.inference_mode():
        main(args)
