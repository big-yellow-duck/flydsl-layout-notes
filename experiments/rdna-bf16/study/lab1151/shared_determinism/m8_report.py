"""Rebuild M8 results from per-step comparisons. No GPU or model required."""

import csv
import io
import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KINDS = ("stock", "native", "ascending", "approx")


def read(tag):
    return [json.loads(s) for s in (HERE / (tag + ".jsonl")).read_text().splitlines()]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def inspect_standalone(hashes):
    up, down = read("m8_order_a")
    for x, k, n, s in ((up, 2048, 1024, 8), (down, 512, 2048, 0)):
        assert x["blocks"] == [(s * j) % (k // 16) for j in range(n // 16)]
        v = x["signature"]
        assert len(v) == k // 16 == len({tuple(v[i:] + v[:i]) for i in range(len(v))})
    meta, *precise = read("m8_variant_a")
    assert hashes == meta["kernels"]
    assert digest(ROOT / "shared_mlp/wide.py") == hashes["wide"]
    assert digest(ROOT / "shared_mlp/ordered.py") == hashes["ordered"]
    assert (
        digest(HERE / "private" / ("m8_shared_" + hashes["native"][:16] + ".py"))
        == hashes["native"]
    )
    approx = read("m8_native_a")
    assert len(approx) == len(precise) == 48
    for i, (a, p) in enumerate(zip(approx, precise, strict=True)):
        assert a["i"] == i == p["i"] and p["native"] == [0, 0, 0]
        if i % 3 != 2:
            assert a["native"] == [0, 0, 0]
    for variant, data, policy in (
        ("matching", precise, "native"),
        ("ascending", precise, "ascending"),
        ("approx", approx, "native"),
    ):
        print(
            variant,
            "standalone hidden, scalar, output mismatches",
            [sum(x[policy][i] for x in data) for i in range(3)],
        )


def results(tag):
    options, plan, *items = read(tag)
    assert (
        options["stage"] == "options"
        and plan["activation"] == "hip"
        and plan["rows"] == [8]
    )
    for filename, sha in options["files"].items():
        path = HERE / filename
        if filename == "../../integration/shared.py" and sha.startswith("ff3f7a4c7ced"):
            # This private control predates the gfx1151 four-slice gate.
            path = HERE / "private/shared_ff3f7a4c7ced.py"
        assert digest(path) == sha, filename
    inspect_standalone(options["kernels"])
    records = items[:8]
    ready = items[8]
    assert (
        ready["stage"] == "ready"
        and ready["cache"] == "bfloat16"
        and ready["mode"] == "FULL_AND_PIECEWISE"
        and ready["calls"] == {k: 80 for k in KINDS[1:]}
    )
    assert items[-1] == {"stage": "complete", "cases": 6}
    known = {
        v["case"]: v
        for v in read("apu_dpp_bf16_a")
        if v["stage"] == "result"
        and v["arm"] == "stock"
        and v["batch"] == 8
        and v["i"] == 0
    }
    assert len(known) == 6
    assert {v["arm"] for v in records} == {
        "worker",
        "stock",
        "native",
        "native2",
        "approx",
        "approx2",
        "ascending",
        "ascending2",
    }
    for row in records:
        assert (
            row["stage"] == "record"
            and not row["misses"]
            and row["attention"] == {"8": 10}
        )
        assert row["rows"] == [8] and row["captured"] == row["ready"]
        independent = row["arm"] in {"stock", "worker"}
        assert row["trials"] == ({} if independent else {"8": 40})
        assert row["independent"] == ({"8": 40} if independent else {})
        assert row["captured"] == ([] if independent else [[8, 1024, 2048, 2112]])
    rows = items[9:-1]
    by = {(r["case"], r["policy"], r["i"]): r for r in rows}
    assert len(by) == len(rows) == 72
    for name, ref in known.items():
        for mode in KINDS:
            first = by[name, mode, 0]
            for i in range(3):
                r = by[name, mode, i]
                assert r["stage"] == "result" and r["dtype"] == "torch.bfloat16"
                for field in ("batch", "steps", "numel", "history", "prompt", "digest"):
                    assert r[field] == ref[field]
                twin = "worker" if mode == "stock" else mode + "2"
                assert r["arm"] == (mode if i < 2 else twin)
                assert r["numel"] == 8 * r["steps"] * 248320
                v = r["compare"]
                for k in ("rows", "top", "changed", "high"):
                    assert len(v[k]) == r["steps"] and v[k][0] == 0
                baseline = first if i else ref
                assert (baseline["sha"] == r["sha"]) == (
                    sum(v["changed"]) == sum(v["rows"]) == 0
                )
                if i or mode in ("stock", "native"):
                    assert baseline["sha"] == r["sha"] and not any(v["top"])
            v = first["compare"]
            n = 8 * (first["steps"] - 1)
            yield {
                "case": name,
                "policy": mode,
                "decode_rows": n,
                "logits": n * 248320,
                "differing_rows": sum(v["rows"]),
                "differing_logits": sum(v["changed"]),
                "argmax_changes": sum(v["top"]),
                "high": sum(v["high"]),
                "ties": sum(v["ties"]),
                "repeat_comparisons": 2 * n,
                "repeat_differing_rows": sum(
                    sum(by[name, mode, i]["compare"]["rows"]) for i in (1, 2)
                ),
                "sha": first["sha"],
            }


def write(path, rows, verify):
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    data = text.getvalue().encode()
    if verify:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("tag", nargs="?", default="apu_bf16_native8_a")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    rows = list(results(a.tag))
    for policy in KINDS:
        print(
            policy,
            {
                key: sum(r[key] for r in rows if r["policy"] == policy)
                for key in (
                    "decode_rows",
                    "differing_rows",
                    "differing_logits",
                    "argmax_changes",
                    "high",
                    "ties",
                    "repeat_comparisons",
                    "repeat_differing_rows",
                )
            },
        )
    write(HERE / (a.tag + "_summary.csv"), rows, a.verify)
