"""Select one physical layout per projection and an independent WMMA reader."""

from statistics import geometric_mean, median

from options import alignment, default, modes, panels, stock


def fit(cases, training):
    buckets = {}
    targets = {}
    for c in cases:
        h, i, t = c["h"], c["i"], c["t"]
        for role, k in (("gate", h), ("down", i)):
            times = {name: median(values) for name, values in c[role].items()}
            base = times["64x64/" + stock(k, t)]
            row = (t, {name: v / base for name, v in times.items()})
            targets.setdefault((h, i, role), []).append(row)
            if (h, i) in training:
                buckets.setdefault((role, alignment(k), default(k)), []).append(row)
    return buckets, targets


def best(rows, k, labels):
    def score(pair):
        panel, mode = pair
        return geometric_mean(
            times[panel + "/" + ("dot" if t == 8 else mode)] for t, times in rows
        )

    return min(((p, m) for p in labels for m in modes(k, 632)), key=score)


def choices(fitted, h, i, t):
    buckets, targets = fitted
    result = {}
    for role, k in (("gate", h), ("down", i)):
        p = alignment(k)
        baseline = stock(k, 632)
        train = buckets.get((role, p, default(k)))
        layout = {
            "native": ("native", baseline),
            "square": ("64x64", baseline),
            "alignment": (p, baseline),
        }
        # Hold physical storage fixed for the ownership-only controls.
        for name, labels in (
            ("native_wave", ["native"]),
            ("aligned_wave", [p]),
            ("joint", panels(k)),
        ):
            layout[name] = (
                best(train, k, labels)
                if train
                else (("native" if name == "native_wave" else p), baseline)
            )
        layout["joint_panel"] = (layout["joint"][0], baseline)
        layout["calibrated"] = best(targets[h, i, role], k, panels(k))
        for name, (panel, mode) in layout.items():
            result.setdefault(name, []).append(
                panel + "/" + ("dot" if t == 8 else mode)
            )
    return {name: tuple(pair) for name, pair in result.items()}
