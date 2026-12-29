"""Retain gate multiplication order and test the remaining epilogue changes."""

from row_factors import SHIFT
from row_factors import options as proposals


def options(table, model, m):
    for candidate in proposals(table, model, m):
        gate = candidate[0]
        # Gate values round to BF16 before the next FP8 conversion.
        # Multiplying the two scale factors first failed a replay.
        if not (gate[6] >> SHIFT & 3):
            yield candidate
