"""Construct an opt-in APU-only module delta for reviewed experimental wins."""

from review import LAB, F, obj, sha

ARCH = "lab1151/rdna_linear/"
MODULES = {
    "ordered_waves": "waves",
    "interleaved_waves": "interleave",
    "staggered_pair": "split_order",
    "hybrid_pair": "hybrid_pair",
}


def adapt(files, decisions):
    """Return new package members without changing the lab or live worker."""
    requested = sorted({r["kind"] for r in decisions} & MODULES.keys())
    assert requested
    sources = {
        run: obj(F / f"{run}.confirm0.sources.json")["sources"]
        for run in {r["evidence"] for r in decisions if r["kind"] in requested}
    }
    return code_delta(files, requested, sources)


def code_delta(files, requested, sources):
    assert requested and sources and set(requested) <= MODULES.keys()
    changes = {}
    for name in ("integration/gdn.py", "preflight.py"):
        old = b'module = "lab1201" if arch == "gfx1201" else "lab1100"'
        assert files[name].count(old) == 1
        changes[name] = files[name].replace(old, b'module = "lab" + arch[3:]')
    plans = {MODULES[k] for k in requested}
    if "interleave" in plans:
        plans.add("waves")
    for mod in sorted(plans):
        path = (
            LAB
            / ("rdna_linear" if mod == "hybrid_pair" else "paired_study")
            / (mod + ".py")
        )
        label = str(path.relative_to(LAB.parent))
        assert all(record[label] == sha(path) for record in sources.values())
        data = path.read_text()
        if mod == "hybrid_pair":
            # The measured adapter restores this start after the original
            # guard. Express that exact permitted geometry directly instead.
            old = " or mat.rotate or dot.reduction != 4:"
            assert data.count(old) == 1
            data = data.replace(
                old,
                " or dot.reduction != 4:\n"
                '        raise ValueError("Invalid hybrid projection geometry")\n'
                "    if bn != 16 or mat.rotate_axis != 0 or mat.rotate * bk != 128:",
            )
        if mod == "interleave":
            data = data.replace("from lab1151.paired_study.waves", "from .waves")
        assert "paired_study" not in data
        changes[ARCH + mod + ".py"] = data.encode()
    resolver = [
        '"""gfx1151 gated projection pair routes, with shared kernels as fallback."""',
        "",
        "from lab1100.rdna_linear.paired import prepare as common",
        "",
        "",
        "def prepare(shape, spec):",
        '    kind = spec["config"]["kernel"]',
    ]
    for kind in requested:
        resolver.extend(
            [
                f'    if kind == "{kind}":',
                f"        from .{MODULES[kind]} import prepare as custom",
                "",
                "        return custom(shape, spec)",
            ]
        )
    resolver.append("    return common(shape, spec)")
    changes[ARCH + "paired.py"] = ("\n".join(resolver) + "\n").encode()
    return changes
