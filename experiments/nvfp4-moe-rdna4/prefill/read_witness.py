"""Exercise single and paired LDS instructions before the timing sweep."""

from ordered_reads import SHIFT
from ordered_reads import options as proposals


def options(table, model, m):
    seen = set()
    for plan in proposals(table, model, m):
        for gate, tile in enumerate(plan[:2]):
            code = tile[6] >> SHIFT
            if not code:
                continue
            key = gate, (code - 1) % 2, (code - 1) // 8 % 4
            if key not in seen:
                yield plan
                seen.add(key)
