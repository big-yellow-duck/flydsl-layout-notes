"""Retune cache hints and row completion after selecting the final matrix tiles."""

from drain_sweep import WIDTHS, collect
from fuse import commit
from late_rows import METHOD, WRAP, reset, threads
from matched_pairs import compatible, complete
from producer_slabs import options as slices
from retention import choices, request

CHECK_WORKLISTS = True


def encoders(tile):
    # Only change the completion code on a tile already using a counter.
    # Split each row across 16, 32 or 64 lanes to find its BF16 peak.
    if not complete(tile) or tile[6] >> 260:
        return
    for mode in range(1, 7):
        if threads(tile) % (32, 16, 64)[(mode - 1) % 3]:
            continue
        base = commit(reset(tile), mode, True)
        yield base
        for batch in (1, 4, 8):
            yield *base[:6], base[6] | (batch << WRAP)


def reducers(tile):
    if not complete(tile) or tile[6] >> 260:
        return
    channels = tile[1]
    current = WIDTHS[tile[5] >> 18 & 7]
    for mode in (7, 8, 11, 12):
        width = 1 << ((mode - 1) % 4)
        if channels % width or threads(tile) % (channels // width):
            continue
        for stripe in dict.fromkeys((0, channels, current)):
            if stripe not in WIDTHS or stripe % channels:
                continue
            base = collect(reset(tile), mode, stripe)
            yield base
            if stripe == current:
                for method in (0, 3, 4):
                    yield *base[:6], base[6] | (1 << WRAP) | (method << METHOD)


def hints(tile):
    yield from choices(tile)
    for store in (0, 2, 3, 4, 7):
        yield request(tile, store)


def candidates(table, model, m):
    for g, d, direct, post in dict.fromkeys(table[model, m]):
        if direct or len(g) != 7 or len(d) != 7 or not (complete(g) or complete(d)):
            continue
        # Keep both ownership and the register schedule. Re-run the K
        # interval choices with the currently selected pitches and hints.
        pair = g, d, False, post
        yield from slices({(model, m): (pair,)}, model, m)
        for a in (*hints(g), *encoders(g)):
            yield a, d, False, post
        for b in (*hints(d), *reducers(d)):
            yield g, b, False, post
        for hint in (0, 2, 3, 4, 7):
            yield request(g, hint), request(d, hint), False, post


def options(table, model, m):
    if m < 1024:
        return
    seen = set(table[model, m])
    for attempt in candidates(table, model, m):
        proposal = compatible(model, *attempt)
        if proposal is not None and proposal not in seen:
            seen.add(proposal)
            yield proposal
