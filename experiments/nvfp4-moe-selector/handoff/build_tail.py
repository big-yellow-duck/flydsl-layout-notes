import shutil
from pathlib import Path
b=Path(__file__).resolve().parent
d=b/'next'
for f in (b/'pre_tail').glob('*.py'):shutil.copyfile(f,d/f.name)
p=d/'selector.py'
s=p.read_text().replace('@dataclass(frozen=True)\nclass ShapeConfig:', '''@dataclass(frozen=True)
class GateTile:
    through: int
    rows: int
    wave_tail: bool = False


@dataclass(frozen=True)
class ShapeConfig:''')
s=s.replace('    # LONG can switch down to cooperative tiles before the gate.\n    wave_gate_limit: int = 0\n    cooperative_rows: int = 128','''    # LONG always uses cooperative down. The gate can switch independently.
    long_gate: tuple[GateTile, ...] = ()''')
s=s.replace('def gate_rows(', 'def gate_layout(').replace(') -> int:\n        # Zero means',') -> tuple[int, bool]:\n        # Zero means')
s=s.replace('''            return DOT_ROWS
        if schedule is Schedule.LONG:
            if tokens <= self.wave_gate_limit:
                return BLOCK_M
            return self.cooperative_rows if routes <= 128 * experts else 96
        return 0''','''            return DOT_ROWS, False
        if schedule is Schedule.LONG:
            for tile in self.long_gate:
                if tokens <= tile.through:
                    return tile.rows, tile.wave_tail
            return (128 if routes <= 128 * experts else 96), False
        return 0, False''')
s=s.replace('wave_gate_limit=2048','long_gate=(GateTile(2048, BLOCK_M),)')
s=s.replace('wave_gate_limit=1280,\n        cooperative_rows=64,','long_gate=(GateTile(1280, BLOCK_M), GateTile(2048, BLOCK)),')
s=s.replace('wave_gate_limit=1280','long_gate=(GateTile(1280, BLOCK_M),)')
s=s.replace('wave_gate_limit=2304,\n        cooperative_rows=64,','''long_gate=(
            GateTile(2304, BLOCK_M),
            GateTile(3327, BLOCK),
            GateTile(8192, 96, wave_tail=True),
        ),''')
p.write_text(s)
p=d/'workspace.py'
s=p.read_text()
s=s.replace('rows: int, gate_rows: int\n)', 'rows: int, gate_rows: int, wave_tail: bool\n)')
s=s.replace('    # Place the 128-bit palette','    if wave_tail:\n        counters += 1\n    # Place the 128-bit palette')
s=s.replace('        spec["short_down"] = (experts, 3)','''        spec["short_down"] = (experts, 3)
        if wave_tail:
            spec["short_gate"] = (experts, 3)''')
s=s.replace('gate_rows = config.gate_rows(', 'gate_rows, wave_tail = config.gate_layout(')
s=s.replace('shapes = _metadata_shapes(routes, experts, schedule, rows, gate_rows)','shapes = _metadata_shapes(routes, experts, schedule, rows, gate_rows, wave_tail)')
p.write_text(s)
p=d/'launch.py'
s=p.read_text()
s=s.replace('            storage.get("short_down", tiles),','            storage.get("short_down", tiles),\n            storage.get("short_gate", tiles),')
s=s.replace('            plan.gate_rows,\n            mixed,\n            stream,','            plan.gate_rows,\n            "short_gate" in storage,\n            mixed,\n            stream,')
s=s.replace('    elif schedule is not Schedule.BATCHED:', '''        if "short_gate" not in storage:
            return
        rows, tiles, total = BLOCK_M, storage["short_gate"], storage["total"][4:]
    if schedule is not Schedule.BATCHED:''')
p.write_text(s)
p=d/'schedule.py'
s=p.read_text().replace('    BLOCK,\n','    BLOCK,\n    BLOCK_M,\n')
s=s.replace('def _tail_rows(count, span):','def _tail_rows(count, span, limit):').replace('last <= TAIL_ROWS','last <= limit')
s=s.replace('    short_down: fx.Tensor,','    short_down: fx.Tensor,\n    short_gate: fx.Tensor,')
a,b0=s.split('@flyc.kernel\ndef _index_impl(')
b0=b0.replace('    GATE_ROWS: fx.Constexpr,','    GATE_ROWS: fx.Constexpr,\n    WAVE_TAIL: fx.Constexpr,')
b0=b0.replace('        short_down,\n        tile_count,','        short_down,\n        short_gate,\n        tile_count,').replace('        GATE_ROWS,\n        MIXED,','        GATE_ROWS,\n        WAVE_TAIL,\n        MIXED,')
s=a+'@flyc.kernel\ndef _index_impl('+b0
s=s.replace('    rows_total = fx.Int32(0)','''    def _emit_tail(dest, expert, end, rows, carry):
        present = (rows > 0).select(fx.Int32(1), fx.Int32(0))
        index, total = _scan_tile(present, carry, scratch)
        if rows > 0:
            dest[index, 0] = expert
            dest[index, 1] = end - rows
            dest[index, 2] = rows
        return total

    rows_total = fx.Int32(0)''')
s=s.replace('    tails_total = fx.Int32(0)','    tails_total = fx.Int32(0)\n    short_gates = fx.Int32(0)')
s=s.replace('_tail_rows(size, BM)', '_tail_rows(size, BM, TAIL_ROWS)')
i=s.index('            has_tail = (extra > 0)')
j=s.index('            gate_base, gates_total',i)
s=s[:i]+'''            tails_total = _emit_tail(short_down, expert, start + size, extra, tails_total)
        if fx.const_expr(GATE_ROWS > 0):
            gate_size = extra if MIXED else size
            if fx.const_expr(WAVE_TAIL):
                tail = _tail_rows(size, GATE_ROWS, BLOCK_M)
                short_gates = _emit_tail(short_gate, expert, start + size, tail, short_gates)
                gate_size = size - tail
            ng = fx.ceildiv(gate_size, GATE_ROWS)
'''+s[j:]
s=s.replace('fx.min(size - j * GATE_ROWS, GATE_ROWS)','fx.min(gate_size - j * GATE_ROWS, GATE_ROWS)')
s=s.replace('            tile_count[3] = tails_total','            tile_count[3] = tails_total\n        if fx.const_expr(WAVE_TAIL):\n            tile_count[4] = short_gates')
p.write_text(s)
p=d/'cooperative.py'
s=p.read_text().replace('    groups = 4 if height == 128 else 2\n    return groups','    return 4 if height >= 128 else 2')
p.write_text(s)
