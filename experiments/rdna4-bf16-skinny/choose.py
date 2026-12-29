from collections import defaultdict

from stats import passed, rows, stats


def measurements():
    old = {}
    for r in rows("base"):
        old[r["id"], r["m"]] = r
    runs = defaultdict(dict)
    for r in list(old.values()) + rows("screen"):
        for key in r["config"]:
            runs[r["id"], r["m"]][key] = r
    return runs


def proposals():
    out = {}
    for pair, records in measurements().items():
        choices = [k for k, r in records.items() if passed(r, k)]
        if choices:
            key = max(
                choices,
                key=lambda k: min(stats(records[k], k)[2], stats(records[k], k)[4]),
            )
            # A challenger must improve the previous passing setting by 1%.
            if (
                "current" in choices
                and key != "current"
                and stats(records[key], key)[1]
                >= 0.99 * stats(records["current"], "current")[1]
            ):
                key = "current"
            out[pair] = (key, records[key]["config"][key])
    return out


if __name__ == "__main__":
    from collections import Counter

    print(len(measurements()), Counter(k for k, c in proposals().values()))
