import sys
from pathlib import Path
p,b=map(Path,sys.argv[1:])
def edit(name,changes):
    file=p/name
    s=file.read_text()
    for old,new in changes:
        assert old in s,(name,old)
        s=s.replace(old,new)
    file.write_text(s)
edit('sweep.py',[('        "gate_rows": gate,','''        "gate_rows": gate,
        "wave_tail": any(name == "short_gate" for name, *_ in plan.metadata),''')])
edit('collect.py',[('backend, bench, inputs, preset','backend, bench, inputs, layout, preset'),('''    record.append(
        [model, m, label, plan.schedule.name, getattr(plan, "gate_rows", None)]
    )''','''    gate = layout(module, plan, (m, k, e, h, i))
    record.append(
        [model, m, label, plan.schedule.name, gate["gate_rows"], gate["wave_tail"]]
    )''')])
edit('counters.py',[('def sequence(schedule, m, e, k, gate_rows=None):','def sequence(schedule, m, e, k, gate_rows=None, wave_tail=False):'),('''    return (
        [(n, n) for n in work + ["palette"]]''','''    if wave_tail:
        assert schedule == "LONG" and gate_rows > 48
        projections["LONG"].insert(1, ("short_gate", "wave"))
    return (
        [(n, n) for n in work + ["palette"]]''')])
edit('outcomes.py',[('return name + f" {height}"','return name + f" {height}" + ("+48" if config.get("wave_tail") else "")'),('    return [tiles - short, r, gates, short]','''    if config.get("wave_tail"):
        tail = sum(0 < n % config["gate_rows"] <= 48 for n in active)
        return [tiles - short, r, gates - tail, short, tail]
    return [tiles - short, r, gates, short]'''),('choose("gate", "light")','choose("gate", "light", "short_gate")')])
edit('report.py',[('        gate = padded({48: 16, 64: 32, 96: 48, 128: 32}[gate_tile])','''        band = {48: 16, 64: 32, 96: 48, 128: 32, 192: 48}[gate_tile]
        gate = padded(band)
        if layout.get("wave_tail"):
            for n in sizes:
                tail = n % gate_tile
                if 0 < tail <= 48:
                    gate += 16 * math.ceil(tail / 16) - band * math.ceil(tail / band)''')])
