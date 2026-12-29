"""Retest column selection with explicit BF16 basis vectors in registers."""

from pair_sum import SHIFT
from pair_sum import options as unfiltered


def options(table, model, m):
    for plan in unfiltered(table, model, m):
        if (plan[1][6] >> SHIFT) & 7 in (0, 1, 2):
            yield plan
