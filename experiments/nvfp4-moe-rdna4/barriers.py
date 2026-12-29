"""Inspect the masked LDS loop without launching any suspect kernels."""

import argparse
import hashlib
import re
from pathlib import Path

import torch
from common import SHAPES, append, digest, load
from compile_panels import operands
from inspect_presets import disassemble
from tune import down_exclusion, rows


def inspect(module, model, tile):
    launcher = module._launch_panel_impl
    launcher._mem_cache.clear()
    launcher._compile_only(*operands(module, model, False, tile))
    (entry,) = launcher._mem_cache.values()
    assert not torch.cuda.is_initialized()
    assert "gfx1201" in entry._ir_text.split('bin = "', 1)[0]
    listing = disassemble(entry._ir_text)
    lines = [
        line.split("//", 1)[0].strip()
        for line in listing.splitlines()
        if line.startswith("\t")
    ]
    snippets = []
    for j, line in enumerate(lines):
        if not line.startswith("s_barrier_signal"):
            continue
        before = j - 1
        if lines[before].startswith("s_wait_dscnt"):
            before -= 1
        if re.match(r"s_cbranch_execz\s+\d+", lines[before]):
            snippets.append(lines[before - 1 : j + 1])
    return {
        "instruction_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        "signals": listing.count("s_barrier_signal"),
        "waits": listing.count("s_barrier_wait"),
        "snippets": snippets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("isa", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    records = rows(args.isa)
    assert next(records)["source"] == digest(args.source)
    module = load(args.source)
    if args.out.exists():
        raise FileExistsError(args.out)
    append(
        args.out,
        {
            "driver": digest(__file__),
            "source": digest(args.source),
            "isa": digest(args.isa),
        },
    )
    for r in records:
        if r["stage"] != "down":
            continue
        model, tile = r["model"], tuple(r["config"])
        reason = down_exclusion(SHAPES[model], tile)
        if not reason:
            continue
        # Remove just the predicate on LDS writes. Both paths still skip
        # loading unused rows. This is a code generation comparison only.
        control = (*tile[:5], tile[5] & ~(1 << 55), tile[6])
        assert tile[5] >> 55 & 3 == 3 and control[5] >> 55 & 3 == 2
        record = {
            "model": model,
            "tile": tile,
            "reason": reason,
            "masked": inspect(module, model, tile),
            "control": inspect(module, model, control),
        }
        append(args.out, record)
        print(
            model, reason, *(len(record[k]["snippets"]) for k in ("masked", "control"))
        )
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
