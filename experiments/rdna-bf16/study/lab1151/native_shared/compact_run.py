"""Try one to four waves per gate/up block without changing K16 order."""

import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path
from unittest.mock import patch

import shared_mlp

from . import compact, grid
from .search import BASE, load, save


def variants(key):
    selected = load(BASE / "joint.json")[key][0]
    yield {"up": {**selected["up"], "waves": 4}, "down": selected["down"]}
    for (waves, pair), unroll, cache, su in product(
        ((2, 1), (1, 0), (2, 0)), (4, 8, 16), (0, 6), (2, 4)
    ):
        cfg = compact.Schedule(
            pair=pair, waves=waves, unroll=unroll, cache=cache, scalar_unroll=su
        )
        yield {"up": asdict(cfg), "down": selected["down"]}


def main():
    mode = sys.argv.pop(1)
    with patch.object(shared_mlp, "gate4", compact, create=True):
        if mode == "grid":
            directory = Path(sys.argv[1])
            directory.mkdir(exist_ok=True)
            source = directory / "raw.json"
            save(source, {k: list(variants(k)) for k in ("8/1", "8/2", "16/1", "16/2")})
            grid.make(directory / "screen.json", [], source)
        elif mode == "trial":
            from . import trial

            assert trial.gate4 is compact
            trial.main()
        elif mode == "prepare":
            dst, src = map(Path, sys.argv[1:])
            grid.make(dst, [], src)
        else:
            raise ValueError(mode)


if __name__ == "__main__":
    main()
