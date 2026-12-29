"""Audit the measured progression, search decisions and selector without a GPU."""

import argparse
import csv
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from common import HERE, MOE, SHAPES, digest, lesson, paired
from compare import samples
from confirm import consistent, decisions, options
from edges import CASES, expect_error, lookup
from history import history
from holdouts import SUITES, fixtures
from launches import verify as verify_launches
from positions import control as single_stream
from positions import per_capture
from predecessors import presets
from recapture import OFFSETS
from recapture import choices as placements
from recapture import key as placement_key
from recompile import pairs
from records import materialize
from retune import nominations
from selection import effective, schedule
from settle import resolved
from tune import down_exclusion, restore, rows

GRID = {(name, 1 << j) for name in SHAPES for j in range(14)}
EAGER = {
    (n, m, a)
    for n in (1, 2)
    for m in (1, 32, 257)
    for a in ("silu", "situ", "gelu_tanh")
}


def activation(value):
    return value if isinstance(value, str) else value[0]


def body(path):
    data = rows(path)
    next(data)
    return list(data)


def key(r):
    return r["model"], r["m"]


def index(records):
    items = {key(r): r for r in records}
    assert len(items) == len(records) and set(items) == GRID
    return items


def verify_routing(record, mib=256):
    model, m = key(record)
    expected = samples(model, m)
    assert expected["seed"] == record["seed"]
    assert expected["counts"] == record["counts"]
    h, i, _, top = SHAPES[model]
    counts = record["counts"]
    assert sum(counts) == m * top
    volume = sum(n > 0 for n in counts) * 3 * h * i * 9 // 16
    assert record["copies"] == max(1, math.ceil(mib * 2**20 / volume))


def verify_checks(node):
    if isinstance(node, list):
        return [v for child in node for v in verify_checks(child)]
    if not isinstance(node, dict):
        return []
    if "relative_l2" in node:
        assert 0 <= node["relative_l2"] < 0.002 and math.isfinite(node["max_abs"])
        return [node["relative_l2"]]
    return [v for child in node.values() for v in verify_checks(child)]


def verify_control(record):
    trials = record["trials"]
    assert record["pick"] == min(trials, key=lambda p: median(trials[p]))
    assert len(verify_checks(record["trial_checks"])) >= len(trials)


def verify_pair(record):
    stats = paired(*record["us"].values())
    assert stats == record["paired"] and stats["pass"]
    assert verify_checks(record["checks"])


def equivalent(expected, actual):
    # Each standalone file omits fields that equal their defaults throughout
    # its table. Reinsert those defaults before comparing with the search.
    if hasattr(expected, "_fields"):
        return type(expected)(**actual._asdict()) == expected
    if isinstance(expected, tuple):
        return (
            isinstance(actual, tuple)
            and len(expected) == len(actual)
            and all(equivalent(x, y) for x, y in zip(expected, actual, strict=True))
        )
    return actual == expected


def halves(before, after):
    """Expose time drift in a paired test without reranking its participants."""
    split = len(before) // 2
    first = paired(before[:split], after[:split])
    second = paired(before[split:], after[split:])
    return {
        "first_half_pct": round(first["saved_pct"], 6),
        "second_half_pct": round(second["saved_pct"], 6),
        "both_halves_pass": first["pass"] and second["pass"],
    }


def predecessors(path, modules, sizes=None, *, models=SHAPES, shared=None):
    """Rebuild the extra check against all previously shipped branch presets."""
    if sizes is None:
        sizes = {m for _, m in GRID if m >= 32}
    items = rows(path)
    header = next(items)
    if shared is not None:
        assert header["shared"] is shared
        assert header["driver"] == digest(HERE / "predecessors.py")
        assert header["capture"] == digest(HERE / "qualify.py")
        assert header["mib"] == 256
    assert header["modules"] == {
        str(j): digest(mod.__file__) for j, mod in modules.items()
    }
    required = {(model, m) for model in models for m in sizes}
    results = []
    for r in items:
        model, m = key(r)
        required.remove((model, m))
        verify_routing(r)
        current = 6 if m <= 128 else 7
        assert r["lesson"] == current
        h, i, e, top = SHAPES[model]
        shape = (m, h, e, i, top)
        same = effective(shape, modules[8]._preset(shape)) == effective(
            shape, modules[current]._preset(shape)
        )
        assert same == r["same"]
        assert r["reused"] == {}
        names = {str(j) for j in range(5, current)}
        assert names == set(r["labels"]) == set(r["best"])
        plans = {label for options in r["labels"].values() for label in options}
        assert plans == set(r["screen_us"])
        observed = (
            {"specialist": current} if same else {"specialist": current, "selector": 8}
        )
        assert set(r["us"]) == set(r["best"].values()) | set(observed)
        assert all(
            len(ts) == header["rounds"] and all(0 < t < math.inf for t in ts)
            for ts in r["us"].values()
        )
        assert set(r["checks"]) == plans | set(observed)
        assert len(verify_checks(r["checks"])) == len(r["checks"])
        assert all(
            len(ts) == header["screen"] and all(math.isfinite(x) and x > 0 for x in ts)
            for ts in r["screen_us"].values()
        )
        for idx, labels in r["labels"].items():
            expected = {
                f"{idx}.{names[0]}": names
                for names in presets(modules[int(idx)], model, shape).values()
            }
            assert labels == expected
            pick = min(labels, key=lambda k: median(r["screen_us"][k]))
            assert pick == r["best"][idx]
            earlier = {
                effective(shape, p) for p in presets(modules[int(idx)], model, shape)
            }
            for label, level in observed.items():
                assert effective(shape, modules[level]._preset(shape)) not in earlier, (
                    "Identical schedule cannot qualify as an improvement",
                    model,
                    m,
                    idx,
                    label,
                )
                stats = paired(r["us"][pick], r["us"][label])
                assert stats == r["comparisons"][f"{idx}_{label}"]
                assert stats["rounds"] == header["rounds"]
                results.append(
                    {
                        "model": model,
                        "m": m,
                        "base": f"{int(idx):02}",
                        "candidate": f"{level:02}",
                        "buffers": "shared" if header.get("shared") else "separate",
                        "distinct": len(labels),
                        "best_base": pick.split(".", 1)[1],
                        **stats,
                        **halves(r["us"][pick], r["us"][label]),
                    }
                )
        assert r["pass"] == all(s["pass"] for s in r["comparisons"].values())
    assert not required
    return results


def check_stream(path):
    records = rows(path)
    header = next(records)
    cases = {(mib, op) for mib in (16, 128, 512) for op in ("read", "write", "copy")}
    for r in records:
        cases.remove((r["mib"], r["mode"]))
        assert len(r["samples"]) == header["rounds"]
        size = r["mib"] * 2**20 * header["rounds"]
        read = sum(v[2] * 1024 for v in r["samples"]) / size
        write = sum((v[3] + v[4]) * 32 for v in r["samples"]) / size
        assert read == r["read"] and write == r["write"]
        assert abs(read - int(r["mode"] != "write")) < 0.01
        if r["mode"] == "copy" and r["mib"] == 512:
            assert write < 0.15
    assert not cases


def selector_api(selector, pilot=False):
    """Check all host choices and every same-geometry pin without a GPU."""
    assert lookup(selector) == 40965
    if not pilot:
        assert verify_launches(selector) == 26 * 15 * len(SHAPES)
        assert selector.select_schedule(0, 192, 3, 64, 2).name == "generic"
        assert selector.select_schedule(23, 2048, 256, 512, 8).name == "Qwen4-m32"
        assert selector.select_schedule(22, 2048, 256, 512, 8).name == "Qwen4-m16"
        expect_error(
            lambda: selector.select_schedule(1, 2048, 256, 512, 8, config="Gemma4-m1")
        )
    for model, m in sorted(GRID):
        h, i, e, top = SHAPES[model]
        shape = (m, h, e, i, top)
        name = selector.select_config(*shape)
        assert name == f"{model}-m{m}"
        assert selector._preset(shape) == selector._preset(shape, config=name)
        assert selector._workspace_spec(shape) == selector._workspace_spec(
            shape, config=name
        )
        for j in range(14):
            label = f"{model}-m{1 << j}"
            plan = selector._preset(shape, config=label)
            assert plan == selector._preset((1 << j, h, e, i, top))
            if not pilot:
                settings = selector.select_schedule(*shape, config=label)
                assert settings.name == label
                assert (settings.gate_up, settings.down, settings[3:]) == plan
                if label == name:
                    assert settings == selector.select_schedule(*shape)
            spec = selector._workspace_spec(shape, config=label)
            assert len({field for field, _, _ in spec}) == len(spec)
            for _, dims, dtype in spec:
                assert all(n >= 0 for n in dims)
                assert isinstance(dtype, torch.dtype)
        other = next(n for n in SHAPES if n != model)
        expect_error(
            lambda shape=shape, other=other: selector._preset(
                shape, config=f"{other}-m1"
            )
        )


def pinned_decisions(base, screen, final, grid=GRID):
    """Recompute nominations, including the second interleaved comparison."""
    table = decisions(base)
    meta = next(rows(screen))
    run = next(rows(final))
    assert meta["kind"] == "pinned"
    assert meta["device"] == run["device"]
    assert meta["base"] == run["baseline"] == digest(base)
    assert run["test"] == [digest(screen)]
    assert meta["mib"] == run["mib"] == 256
    assert run["rounds"] >= meta["rounds"] >= 40 and meta["screen"] >= 8
    entries = body(screen)
    assert len(entries) == len(grid) and {key(r) for r in entries} == grid
    for r in entries:
        verify_routing(r)
        assert len(verify_checks(r["checks"])) == len(r["aliases"])
        for group in ("screen_us", "us"):
            assert all(0 < t < math.inf for series in r[group].values() for t in series)
        if r["auto"] == r["winner"]:
            assert r["change"] is None
    proposed = nominations(screen, table)
    entries = body(final)
    assert len(entries) == len(proposed) and {key(r) for r in entries} == set(proposed)
    for r in entries:
        verify_routing(r)
        choices = options(table[key(r)], [proposed], key(r), run["count"])
        assert [restore(t["plan"]) for t in r["runs"]] == choices
        for t in r["runs"]:
            assert verify_checks(t["check"])
            assert len(t["us"]) == run["rounds"]
            assert all(0 < v < math.inf for v in t["us"])
    return history([base, final])


def process(paths, lessons, pilot, *, snapshot=False):
    results = []

    def collect(number, base, r, stat):
        if base == 4:
            label = "selector" if number == 8 else "specialist"
            before, after = r["us"]["tuned"], r["us"][label]
        else:
            before, after = r["us"].values()
        assert paired(before, after) == stat
        results.append(
            {
                "lesson": f"{number:02d}",
                "base": f"{base:02d}",
                "shape": r.get("model", "512/256/16/2"),
                "activation": activation(r["act"])
                if "act" in r
                else {"Inkling": "situ", "Gemma4": "gelu_tanh"}.get(r["model"], "silu"),
                "m": r["m"],
                "mode": "eager" if base < 3 else "graph",
                "base_config": r.get("pick", r.get("control")),
                "baseline_us": round(stat["old_us"], 6),
                "candidate_us": round(stat["new_us"], 6),
                "paired_saved_pct": round(stat["saved_pct"], 6),
                "wins": stat["wins"],
                "rounds": stat["rounds"],
                "pass": stat["pass"],
                **halves(before, after),
            }
        )

    for name in ("early", "eager-tuned"):
        group = body(paths[name])
        assert len(group) == len(EAGER)
        assert {
            (r["base"], r.get("m", r.get("t")), activation(r["act"])) for r in group
        } == EAGER
        for r in group:
            verify_pair(r)
            if name == "eager-tuned":
                verify_control(r)
                collect(r["base"] + 1, r["base"], r, r["paired"])
    for r in body(paths["packed"]):
        verify_pair(r)
    expanded_controls = index(body(paths["packed-tuned"]) + body(paths["packed-extra"]))
    packed = index(body(paths["control-tuned"]))
    for k, r in expanded_controls.items():
        verify_pair(r)
        for item in (r, packed[k]):
            verify_routing(item)
            verify_control(item)
        collect(4, 3, r, r["paired"])

    selected = "pilot" if pilot else "qualified"
    meta = next(rows(paths[selected]))
    assert meta["control"] == digest(paths["control-tuned"])
    mods = {4: lesson(MOE, 4), **{j: lesson(lessons, j) for j in range(5, 9)}}
    assert meta["modules"] == {str(j): digest(mod.__file__) for j, mod in mods.items()}
    selector_api(mods[8], pilot)
    plans = None if pilot or snapshot else decisions(paths["cropped"])
    final = index(body(paths[selected]))
    for (model, m), r in final.items():
        verify_routing(r)
        assert r["control"] == packed[model, m]["pick"]
        assert r["pinned_equal"]
        assert r["pass"] == all(pair["pass"] for pair in r["versus"].values())
        if not snapshot:
            assert r["pass"]
        level = 5 if m <= 16 else 6 if m <= 128 else 7
        assert r["lesson"] == level
        h, i, e, top = SHAPES[model]
        shape = m, h, e, i, top
        for pos, (who, number) in enumerate((("specialist", level), ("selector", 8))):
            mod = mods[number]
            assert r["label"] == mod.select_config(*shape) == f"{model}-m{m}"
            layout = mod._preset(shape)
            assert r[who] == json.loads(json.dumps(layout))
            if plans:
                assert equivalent(
                    schedule(plans[model, m][pos], SHAPES[model]), layout
                ), (model, m, who)
            for k in ("tuned", "default"):
                actual = paired(r["us"][k], r["us"][who])
                assert actual == r["versus"][k + "_" + who]
                assert actual["rounds"] == meta["rounds"] and actual["pass"]
                if k == "tuned" and (number != 8 or not snapshot):
                    collect(number, 4, r, actual)
        if pilot:
            assert r["same"] == (r["selector"] == r["specialist"])
        else:
            same = effective(shape, mods[8]._preset(shape)) == effective(
                shape, mods[level]._preset(shape)
            )
            assert r["same"] == same
            if not same:
                actual = paired(r["us"]["specialist"], r["us"]["selector"])
                assert actual == r["versus"]["specialist_selector"]
                if not snapshot:
                    assert actual["pass"]
            else:
                assert "specialist_selector" not in r["versus"]
        assert len(verify_checks(r["checks"])) == 12
    assert Counter(r["lesson"] for r in results) == {
        "02": 9,
        "03": 9,
        "04": 70,
        "05": 25,
        "06": 15,
        "07": 30,
        **({} if snapshot else {"08": 70}),
    }
    return results


def instructions(path, lessons, repeats=None):
    """Verify both halves of every specialist and the complete selector."""
    generated = rows(path)
    header = next(generated)
    modules = {j: lesson(lessons, j) for j in range(5, 9)}
    assert header["arch"] == "gfx1201"
    assert header["modules"] == {
        str(idx): digest(mod.__file__) for idx, mod in modules.items()
    }
    pending = {}
    for idx, mod in modules.items():
        for label, (gate, down, _) in mod._PRESETS.items():
            for stage, (kind, cfg) in (("gate", gate), ("down", down)):
                variants = (
                    mod._panel_tiles(cfg)
                    if kind == "panel" and hasattr(mod, "_panel_tiles")
                    else (cfg,)
                )
                for i, v in enumerate(variants):
                    pending[idx, label, stage, bool(i)] = (
                        kind,
                        json.loads(json.dumps(v)),
                    )
    assert sum(not key[-1] for key in pending) == 280

    def check(r):
        key = r["index"], r["label"], r["stage"], r["secondary"]
        assert pending[key] == (r["kind"], r["layout"])
        assert len(bytes.fromhex(r["instruction_sha256"])) == 32
        dot = r["kind"] in ("dot", "quant_dot", "dot_sum", "quant_sum")
        assert r["fp8_opcode"] == (
            "v_dot4_f32_fp8_fp8" if dot else "v_wmma_f32_16x16x16_fp8_fp8"
        )
        assert r["fp8_instructions"] > 0
        assert r["group_segment_fixed_size"] <= 65536
        assert all(
            r[k] == 0
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        )
        return key, r["instruction_sha256"]

    emitted = {}
    for record in generated:
        key, signature = check(record)
        assert key not in emitted
        emitted[key] = signature
    assert emitted.keys() == pending.keys()
    # A compiler can choose different register pairings between two builds
    # of the very same file. Check each original difference on fresh builds.
    controls = list(pairs(modules, emitted))
    if repeats is None:
        for a, b in controls:
            assert emitted[a] == emitted[b], (a, b)
        return
    builds = rows(repeats)
    meta = next(builds)
    assert meta["original"] == digest(path)
    assert meta["driver"] == digest(HERE / "recompile.py")
    assert meta["arch"] == header["arch"] and meta["disk_cache"] is False
    assert meta["rounds"] >= 4
    observed = {key: Counter() for pair in controls for key in pair}
    for record in builds:
        key, signature = check(record)
        observed[key][signature] += 1
    for a, b in controls:
        assert sum(observed[a].values()) == sum(observed[b].values()) == meta["rounds"]
        assert observed[a].keys() & observed[b].keys(), (a, b, observed)
        print(a[1], a[2], "distinct cold builds", len(observed[a]), len(observed[b]))


def register_controls(paths):
    """Recompute useful FP8 rates and compare like-for-like K16 schedules."""
    for study, expected in (("limits", 216), ("dual-check", 196)):
        kernels = paths[study + "-isa"]
        source = next(rows(kernels))
        meta = next(rows(paths[study]))
        assert meta["isa"] == digest(kernels)
        assert all(meta[k] == v for k, v in source.items())
        assert meta["device"]["pci_bus"] == 114 and meta["device"]["rocr"] == "1"
        assert meta["rounds"] == 21
        compiled = {tuple(item["config"]): item for item in body(kernels)}
        assert len(compiled) == expected
        rates = {}
        for item in body(paths[study]):
            cfg = tuple(item["config"])
            code = compiled.pop(cfg)
            assert not any(
                code[k]
                for k in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                )
            )
            times = item["us"]
            assert len(times) == meta["rounds"] and all(0 < t < math.inf for t in times)
            m, n, unroll = cfg[:3]
            ops = meta["waves"] * meta["steps"] * m * n * 32
            rates[cfg] = ops / median(times) / 1e6
            assert math.isclose(rates[cfg], item["tflops"], rel_tol=1e-12)
            if study == "dual-check":
                assert code["fp8_opcode"] == "v_wmma_f32_16x16x16_fp8_fp8"
                # LLVM can further unroll the loop. Each WMMA produces
                # eight values per lane. VOPD prints both FMAC opcodes.
                copies, rem = divmod(code["fp8_instructions"], m * n * unroll // 256)
                assert not rem and copies in (1, 2, 4)
                assert (
                    sum(code[k] for k in ("dual_fmac", "scalar_fma", "scalar_fmac"))
                    == 8 * code["fp8_instructions"]
                )
                if cfg[4]:
                    assert code["dual_fmac"] == 8 * code["fp8_instructions"]
                    assert code["scalar_fma"] == code["scalar_fmac"] == 0
        assert not compiled and len(rates) == expected
        if study == "limits":
            assert digest(Path(__file__).with_name("limits.py")) == meta["driver"]
            peaks = [
                round(
                    max(v for cfg, v in rates.items() if cfg[-2:] == (decode, scale)), 2
                )
                for scale in (False, True)
                for decode in (False, True)
            ]
            assert peaks == [290.84, 262.97, 163.66, 156.78]
        else:
            auto = {cfg[:3]: v for cfg, v in rates.items() if not cfg[4]}
            forced = [(cfg[:3], v) for cfg, v in rates.items() if cfg[4]]
            assert len(auto) == 20 and len(forced) == 176
            assert {k for k, _ in forced} == set(auto)
            assert all(v < auto[k] for k, v in forced)
            assert round(max(auto.values()), 2) == 151.97
            assert round(max(v for _, v in forced), 2) == 146.23


def edge_checks(path, pilot=False):
    data = body(path)
    expected = {(level, shape) for level in CASES for shape in CASES[level]}
    apis = set(CASES)
    common = {
        "in_place": "ValueError",
        "wrong_dtype": "TypeError",
        "strided": "ValueError",
        "activation": "ValueError",
        "cap": "ValueError",
        "workspace": "TypeError",
        "scratch_alias": "ValueError",
        "invalid_indices": "TypeError",
    }
    if not pilot:
        common.update(
            partial_overlap="ValueError",
            misaligned_input="ValueError",
            misaligned_output="ValueError",
            misaligned_scratch="ValueError",
            autograd="RuntimeError",
            autocast="RuntimeError",
        )
    for item in data:
        level = item["index"]
        if "api" in item:
            apis.remove(level)
            errors = dict(common)
            if level == 8:
                errors.update(geometry="ValueError", missing="ValueError")
                assert item["lookups"] == 40965
            assert item["api"] == errors, (level, item["api"])
        else:
            expected.remove((level, tuple(item["shape"])))
            assert item["checks"]["all_invalid"]
            assert len(verify_checks(item["checks"])) == 4
    assert not expected and not apis


def sentinel_checks(path, root):
    data = rows(path)
    header = next(data)
    assert header["driver"] == digest(HERE / "sentinels.py")
    assert header["selector"] == digest(lesson(root, 8).__file__)
    pending = {f"{name}-m{size}": name for name, size in GRID}
    for record in data:
        name = pending.pop(record["preset"])
        assert name == record["model"]
        assert record["tokens"] == 128
        assert record["elements"] == 128 * SHAPES[name][0]
        assert record["typed_equal"] and record["different"] == 0
        assert record["check"] == {"relative_l2": 0.0, "max_abs": 0.0}
    assert not pending


def checks(paths, pilot):
    prefix = "pilot-" if pilot else ""
    standalone = body(paths[prefix + "standalone"])
    assert len(standalone) == 9
    for r in standalone:
        assert [(v["kind"], v["exit"], v["pass"]) for v in r["runs"]] == [
            ("solution", 0, True),
            ("practice", 1, True),
            ("completed", 0, True),
        ]
        if not pilot:
            folder = (
                MOE.parent / "format" if r["folder"] == "04-fp8-experts" else MOE
            ) / r["folder"]
            for f in ("solution", "practice"):
                assert digest(folder / (f + ".py")) == r[f]
    edge_checks(paths[prefix + "edges"], pilot)
    if pilot:
        return
    sentinel_checks(paths["sentinels"], MOE)
    skew = body(paths["skew"])
    repeats = next(rows(paths["skew"]))["repeats"]
    assert repeats >= 12 and len(skew) == 70
    assert {r["preset"] for r in skew} == {f"{model}-m{m}" for model, m in GRID}
    for r in skew:
        assert r["checks"]["all_invalid"] and len(verify_checks(r["checks"])) == 3
        assert set(r["stability"]) == set(r["checks"])
        for case, result in r["stability"].items():
            assert 0 <= result["changed"] < repeats
            assert 0 <= result["max_abs_if_changed"] < math.inf
            if case == "all_invalid":
                assert result["changed"] == 0
    register_controls(paths)
    instructions(paths["presets-isa"], MOE, paths["recompiled"])
    routes = {(suite, r["case"]): digest(path) for suite, r, path in fixtures(SUITES)}
    for r in body(paths["holdouts"]):
        assert r["router"] == routes.pop((r["suite"], r["case"]))
        assert r["pinned_equal"] and verify_checks(r["checks"])
        assert r["paired"] == paired(r["us"]["tuned"], r["us"]["auto"])
    assert not routes
    extra = body(paths["traffic"])
    assert len(extra) == 40
    assert {key(r) for r in extra} == {k for k in GRID if k[1] <= 128}
    for r in extra:
        assert r["active_mib"]["larger"] > r["active_mib"]["primary"] >= 256
        assert len(verify_checks(r["checks"])) == 2
    scales = body(paths["scale-traffic"])
    assert len(scales) == 40 and {key(r) for r in scales} == {key(r) for r in extra}
    for r in scales:
        assert r["passes"] >= 2 and len(verify_checks(r["checks"])) == 2
        assert r["scale_mib"]["spread"] == r["passes"] * r["scale_mib"]["primary"]
        assert r["reuse"] == paired(r["us"]["spread"], r["us"]["primary"])


def matched_controls(paths):
    """Verify single-field comparisons and replay both halves of each timing run."""
    result = []
    for field, codes, table, study in (
        ("stagger", 31 << 39, "rotated", "rotation-control"),
        ("store_policy", 7 << 44, "cached", "store-control"),
        ("partition", 31 << 49, "fragmented", "fragment-control"),
        ("wave_map", 15 << 58, "remapped", "wave-control"),
        ("binding", 15 << 54, "tied", "binding-control"),
    ):
        current = decisions(paths[table])
        data = rows(paths[study])
        header = next(data)
        assert header["base"] == digest(paths[table])
        assert header["mib"] == 256 and header["rounds"] == 64
        seen = set()
        for r in data:
            verify_routing(r)
            model, m = key(r)
            assert (model, m) not in seen
            seen.add((model, m))
            g, d, direct, post = plan = current[model, m][1]
            left = (*g[:6], g[6] & ~codes) if len(g) == 7 else g
            right = (*d[:6], d[6] & ~codes) if len(d) == 7 else d
            control = left, right, direct, post
            runs = r["runs"]
            assert len(verify_checks(runs)) == len(runs)
            times = {restore(t["plan"]): t["us"] for t in runs}
            assert all(len(t) == 64 for t in times.values())
            assert len(times) == len(runs) and plan != control
            assert set(times) == {
                (a, b, direct, post) for a in (g, left) for b in (d, right)
            }
            before, after = times[control], times[plan]
            gate, down, _ = schedule(plan, SHAPES[model])
            result.append(
                {
                    "field": field,
                    "model": model,
                    "m": m,
                    "gate_code": getattr(gate[1], field, 0),
                    "down_code": getattr(down[1], field, 0),
                    **paired(before, after),
                    **halves(before, after),
                    "confirmed": consistent(before, after),
                }
            )
        if field != "store_policy":
            assert seen == {
                k
                for k, (_, p) in current.items()
                if any(len(t) == 7 and t[6] & codes for t in p[:2])
            }
        else:
            assert len(seen) == 5 and {name for name, _ in seen} == set(SHAPES)
    return result


def capture_order(paths):
    """Check the factorial controls at each allocation and capture order."""
    runs = rows(paths["recapture"])
    h = next(runs)
    tables = paths["tied"], paths["remapped"]
    assert h["tables"] == [digest(t) for t in tables]
    assert tuple(h["offsets"]) == OFFSETS and h["captures"] == 4
    assert h["rounds"] == 40 and h["mib"] == 256
    plans = list(placements(*tables))
    expected = set(itertools.product(OFFSETS, range(h["captures"])))
    addresses = {}
    slow = Counter()
    for record in runs:
        verify_routing(record)
        offset, capture = record["offset"], record["capture"]
        expected.remove((offset, capture))
        addr = tuple(record["modulo_2mib"])
        assert len(addr) == 4 and addr == addresses.setdefault(offset, addr)
        order = plans.copy()
        random.Random(record["seed"] + capture).shuffle(order)
        trials = record["runs"]
        assert [restore(t["plan"]) for t in trials] == order
        assert len(verify_checks(trials)) == 8
        assert all(len(t["us"]) == h["rounds"] for t in trials)
        overlap = [placement_key(p)[2] for p in order]
        rank = max(range(8), key=lambda i: median(trials[i]["us"]))
        slow[overlap[rank], sum(overlap[:rank]) + 1] += 1
    assert not expected and len(set(addresses.values())) == len(OFFSETS)
    return slow


def capture_pairs(paths, name):
    """Ensure each capture position contributes to both halves of the comparison."""
    study = paths["positions-" + name]
    table = decisions(paths[name])
    remaining = {k for k, (_, p) in table.items() if single_stream(p)}
    runs = rows(study)
    h = next(runs)
    count = h["captures"]
    assert count >= 2 and h["rounds"] % (2 * count) == 0
    assert h["baseline"] == digest(paths[name]) and h["mib"] == 256
    for record in runs:
        verify_routing(record)
        remaining.remove(key(record))
        _, plan = table[key(record)]
        trials = record["runs"]
        assert [restore(t["plan"]) for t in trials] == [single_stream(plan), plan]
        assert len(verify_checks(trials)) == 2
        assert all(len(t["us"]) == h["rounds"] for t in trials)
        assert record["positions"] == per_capture(record, plan, count)
    assert not remaining
    return history([paths[name], study])


def barrier_checks(paths, study):
    """Match the CPU disassembly records to exclusions in the actual GPU run."""
    checks = rows(paths[study + "-barriers"])
    meta = next(checks)
    assert meta["isa"] == digest(paths[study + "-isa"])
    records = rows(paths[study])
    screen = next(records)
    assert meta["source"] == screen["source"] and meta["isa"] == screen["isa"]
    blocked = []
    for r in checks:
        model, tile = r["model"], r["tile"]
        assert r["reason"] == down_exclusion(SHAPES[model], tile)
        blocked.append([model, "down", tile, r["reason"]])
        for name in ("masked", "control"):
            test = r[name]
            assert test["signals"] == test["waits"] and test["signals"] >= 2
            assert bool(test["snippets"]) == (name == "masked")
    assert blocked == screen["blocked"]
    assert len(blocked) == {"refit": 7, "hybrid": 9}[study]
    assert sum(x[-1] == "stalled capture" for x in blocked) == (
        2 if study == "refit" else 0
    )
    for r in records:
        if r["stage"] == "down":
            assert all(
                down_exclusion(SHAPES[r["model"]], v["config"]) is None
                for v in r["runs"]
            )


def search(paths):
    assert capture_order(paths) == {(1, 2): 16}
    for name in ("concurrent", "refitted"):
        capture_pairs(paths, name)
    for study in ("refit", "hybrid"):
        barrier_checks(paths, study)
    for result, series in (
        ("second", ("rank", "confirmed", "recheck")),
        ("third", ("second", "adapted")),
        ("fourth", ("third", "epifinal")),
        ("fifth", ("fourth", "overlap-final")),
        ("sixth", ("fifth", "reconsider")),
        ("seventh", ("resolved", "trimmed")),
        ("eighth", ("seventh", "front-final")),
        ("ninth", ("chosen", "duo-final")),
        ("tenth", ("ninth", "delay-final")),
        ("eleventh", ("tenth", "bypass-final")),
        ("twelfth", ("eleventh", "broadcast-final")),
        ("thirteenth", ("twelfth", "twin-final")),
        ("fourteenth", ("thirteenth", "mix-final")),
        ("fifteenth", ("fourteenth", "transfer-final")),
        ("sixteenth", ("selected", "resident-final")),
        ("seventeenth", ("sixteenth", "deep-final")),
        ("eighteenth", ("seventeenth", "zipped-final")),
        ("nineteenth", ("eighteenth", "cache-final")),
        ("twentieth", ("nineteenth", "ahead-final")),
        ("pairedrows", ("twentieth", "metadata-final")),
        ("wider", ("pairedrows", "width-final")),
        ("rowwise", ("wider", "rowfusion-final")),
        ("assembled", ("rowwise", "mesh-final")),
        ("extended", ("assembled", "longfront-final")),
        ("boundary", ("extended", "crossover-final")),
        ("residue", ("boundary", "ragged-final")),
        ("pitched", ("residue", "pitch-final")),
        ("rotated", ("pitched", "stagger-final")),
        ("cached", ("rotated", "store-final")),
        ("concurrent", ("cached", "parallel-final")),
        ("fragmented", ("concurrent", "fragment-final")),
        ("tied", ("fragmented", "tie-final")),
        ("remapped", ("tied", "waves-final")),
        ("converted", ("remapped", "convert-final")),
        ("refitted", ("converted", "refit-final")),
        ("scaled", ("refitted", "scalebank-final")),
        ("aligned", ("scaled", "aligned-final")),
        ("issued", ("aligned", "interleave-final")),
        ("occupied", ("issued", "occupancy-final")),
        ("pairscales", ("occupied", "scalepair-final")),
        ("unrolled", ("pairscales", "warp-final")),
        ("exchanged", ("unrolled", "exchange-final")),
        ("written", ("exchanged", "writes-final")),
        ("cache_fit", ("written", "cache_grid-final")),
        ("compacted", ("cache_fit", "compact-final")),
        ("batched", ("compacted", "batch-final")),
        ("joined", ("batched", "join-final")),
        ("held", ("joined", "hold-final")),
        ("biased", ("held", "bias-final")),
        ("adjacent", ("biased", "vector-final")),
        ("rescaled", ("adjacent", "tail-final")),
        ("reordered", ("rescaled", "visit-final")),
        ("halved", ("reordered", "halves-final")),
        ("reconciled", ("halved", "reconcile-final")),
        ("woven", ("reconciled", "weave-final")),
        ("counted", ("woven", "valid-final")),
        ("divisors", ("counted", "irregular-final")),
        ("zeroed", ("divisors", "zero-final")),
        ("hybridized", ("zeroed", "hybrid-final")),
        ("slabs", ("hybridized", "slab-final")),
        ("factored", ("slabs", "fold-final")),
        ("issuedpairs", ("factored", "dual-final")),
        ("cohorts", ("issuedpairs", "cohort-final")),
        ("prefetched", ("cohorts", "lookahead-final")),
        ("pipelined", ("prefetched", "ldswrite-final")),
        ("multicolumn", ("pipelined", "channels-final")),
        ("transferred", ("multicolumn", "peers-final")),
        ("peeled", ("transferred", "peel-final")),
        ("repaired", ("peeled", "pairing-final")),
        ("uniform", ("repaired", "offset-final")),
        ("narrowed", ("uniform", "fringe-final")),
        ("cyclic_rows", ("narrowed", "cyclic-final")),
        ("phased", ("cyclic_rows", "phase-final")),
        ("retained", ("phased", "retention-final")),
        ("route_cached", ("retained", "route_cache-final")),
        ("revisited", ("route_cached", "revisit-final")),
        ("challenged", ("revisited", "corners-final")),
        ("balanced", ("challenged", "transition-final")),
        ("cropped", ("balanced", "trimming-final")),
    ):
        assert history([paths[k] for k in series]) == decisions(paths[result])
    assert resolved(paths["sixth"], paths["crossings"]) == decisions(paths["resolved"])
    assert resolved(paths["eighth"], paths["dispatch"]) == decisions(paths["chosen"])
    assert resolved(paths["fifteenth"], paths["switches"]) == decisions(
        paths["selected"]
    )
    assert set(decisions(paths["cropped"])) == GRID


def write(path, items):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--branches", type=Path)
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without Python -O so verification is enabled.")
    with materialize() as (paths, _):
        results = process(paths, args.lessons, args.pilot)
        checks(paths, args.pilot)
        if not args.pilot:
            search(paths)
            controls = matched_controls(paths)
            if args.controls:
                write(args.controls, controls)
            check_stream(paths["stream-profile"])
            mods = {
                4: lesson(MOE, 4),
                **{j: lesson(args.lessons, j) for j in range(5, 9)},
            }
            extra = predecessors(paths["predecessors"], mods, shared=False)
            extra += predecessors(paths["shared"], mods, {256, 512}, shared=True)
            if args.branches:
                write(args.branches, extra)
            print(
                "Earlier specialist checks",
                sum(r["pass"] for r in extra),
                "of",
                len(extra),
            )
            assert all(r["pass"] for r in extra)
        assert not torch.cuda.is_initialized()
        if args.write:
            write(args.write, results)
        for j in range(2, 9):
            subset = [r for r in results if r["lesson"] == f"{j:02d}"]
            print(
                j,
                len(subset),
                "cases, smallest paired saving",
                min(r["paired_saved_pct"] for r in subset),
            )
    print("All checks passed")


if __name__ == "__main__":
    main()
