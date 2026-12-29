"""Retest only slot pairs after column selection failed the replay reference."""

from pair_sum import SHIFT
from pair_sum import options as unfiltered


def options(table, model, m):
    for plan in unfiltered(table, model, m):
        if (plan[1][6] >> SHIFT) & 7 not in (1, 2):
            yield plan
