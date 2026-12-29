"""Validate screening winners on the other R9700."""

import bench
from choose import proposals
from configs import current
from kernel import Config

if __name__ == "__main__":
    winners = proposals()

    def finalists(sid, m, n, k):
        if (sid, m) not in winners:
            return {}
        key, cfg = winners[sid, m]
        cases = {key: Config(**cfg)}
        if key == "other":
            cases["current"] = current(m, n, k)
        return cases

    bench.grid = sorted(bench.grid + [5, 6, 7], reverse=True)
    bench.execute("verify", bench.shapes[1 - bench.gpu :: 2], finalists, 24)
