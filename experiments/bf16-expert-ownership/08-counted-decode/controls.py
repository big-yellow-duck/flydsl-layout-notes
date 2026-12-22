"""Build diagnostic schedules in a temporary directory for compare.py."""

CONTROLS = {"plain", "unpaced", "full", "halved", "paced07"}


def control(name, counted, ranks):
    """Vary the admission rule only. Keep each variant's source hash in the report."""
    assert name in CONTROLS
    if name == "paced07":
        # Negative control. Give the original stripes the same 64 start offsets,
        # keyed by expert, before their first batch.
        text = ranks.read_text().replace(
            "from flydsl._mlir.dialects import llvm",
            "from flydsl._mlir.dialects import llvm, rocdl",
        )
        start = text.index(
            "    for batch in range(fx.ceildiv(remaining, ROWS * STRIPES)):"
        )
        return (
            text[:start]
            + """    if remaining > 0:
        for tick in range((expert % 64) * 8):
            rocdl.s_sleep(15)
"""
            + text[start:]
        )

    text = counted.read_text()
    if name in ("plain", "full", "halved"):
        # Use all live workers or two passes for every count.
        start = text.index("        # On gfx1151 two nearly full passes")
        end = text.index("        stop = fx.Int32(0)", start)
        replacement = ""
        if name == "halved":
            replacement = (
                "        stride = fx.max(1, fx.min(WORKERS, fx.ceildiv(live, 2)))\n"
            )
        text = text[:start] + replacement + text[end:]
    if name in ("plain", "unpaced"):
        start = text.index("            # Separate the start")
        end = text.index("\n    for task in range(worker, stop, stride):", start)
        text = text[:start] + text[end:]
    return text
