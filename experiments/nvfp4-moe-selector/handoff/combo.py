from helpers import *
from routes import skew
from functools import cache

@cache
def longgate(n):
    edits={'config':[('return 128 if fits_gate else 96',f'return {n}')],
           'schedule':[('HEIGHT = gate_rows(R, E)',f'HEIGHT = {n}')]}
    if n==48:
        code=(B/'baseline/launch.py').read_text()
        start=code.index('    _launch_cooperative_impl(\n        x,')
        end=code.index('    for work, count, height',start)
        edits['launch']=[(code[start:end],'''    _launch_wave_impl(
        x, w1, s1, table[:E], weights, ids, gate_tiles, gate_tiles,
        total[2:], act, intermediate, H, TOP_K, activation, _aligned(x, w1, s1, 8),
        48, False, w1.numel() >= 2**31, gate_tiles.shape[0], stream,
    )
''')]
    if n>=192: edits["cooperative"]=[("4 if height == 128 else 2","4 if height >= 128 else 2")]
    return mod(f'longgate{n}',edits)

from routes import traces,load
@cache
def hybrid(n,cut,mode,down=64,tail=32):
    # Reuse the 48-row wave gate only for short gate descriptors.
    edits={'config':[('return 128 if fits_gate else 96',f'return {n}')],
        'workspace':[('4 if schedule is Schedule.LONG', '5 if schedule is Schedule.LONG'),
        ('spec["short_down"] = (experts, 3)','spec["short_down"] = (2 * experts, 3)')],
        'launch':[('    for work, count, height in (','''    short = storage["short_down"][E:]
    _launch_wave_impl(
        x, w1, s1, table[:E], weights, ids, short, short,
        total[4:], act, intermediate, H, TOP_K, activation, _aligned(x, w1, s1, 8),
        48, False, w1.numel() >= 2**31, short.shape[0], stream,
    )
    for work, count, height in ('''),
        ('(storage["short_down"], total[3:]', '(storage["short_down"][:E], total[3:]')],
        'schedule':[
        ('    tails_total = fx.Int32(0)', '    tails_total = fx.Int32(0)\n    short_gates = fx.Int32(0)'),
        ('            HEIGHT = gate_rows(R, E) if BM == BLOCK else DOT_ROWS\n            ng = fx.ceildiv(extra if MIXED else size, HEIGHT)',f'''            HEIGHT = {n} if BM == BLOCK else DOT_ROWS
            gate_size = size
            if fx.const_expr(BM == BLOCK):
                last = {"size % HEIGHT" if mode else "size"}
                end = (last <= {cut}).select(last, fx.Int32(0))
                gate_size = size - end
                present = (end > 0).select(fx.Int32(1), fx.Int32(0))
                idx, short_gates = _scan_tile(present, short_gates, scratch)
                if end > 0:
                    short_down[E + idx, 0] = expert
                    short_down[E + idx, 1] = start + gate_size
                    short_down[E + idx, 2] = end
            ng = fx.ceildiv(extra if MIXED else gate_size, HEIGHT)'''),
        ('fx.min(size - j * HEIGHT, HEIGHT)', 'fx.min(gate_size - j * HEIGHT, HEIGHT)'),
        ('tile_count[3] = tails_total','tile_count[3] = tails_total\n            tile_count[4] = short_gates')]}
    if n>=192: edits["cooperative"]=[("4 if height == 128 else 2","4 if height >= 128 else 2")]
    if down!=64:
        edits['workspace'].append(('        return BLOCK\n',f'        return {down}\n'))
        edits['schedule'].extend([('BM == BLOCK',f'BM == {down}'),('last <= TAIL_ROWS',f'last <= {tail}')])
        edits['launch'].extend([('(tiles, total, BLOCK)',f'(tiles, total, {down})'),('total[3:], TAIL_ROWS','total[3:], '+str(tail))])
    tag='' if down==64 else f'd{down}t{tail}'
    return mod(f'gt{n}r{cut}m{mode}'+tag,edits)

def opts(model,m):
    choices={'orig':(launch,None)}
    if m<=3328:
        choices['g64']=(longgate(64),'LONG')
        choices['g64t32']=(hybrid(64,32,1),'LONG')
        choices['g64t48']=(hybrid(64,48,1),'LONG')
    choices['g96t48']=(hybrid(96,48,1),'LONG')
    choices['g128t48']=(hybrid(128,48,1),'LONG')
    if m>=3328:
        choices['g96t48d96_32']=(hybrid(96,48,1,96,32),'LONG')
        choices['g96t48d96_64']=(hybrid(96,48,1,96,64),'LONG')
    return choices
cases={}
for model,ms in [('Qwen3.8',(2304,2432,2560,2752,2880,3072,3200,3328,3584,3840,4096,4352,4608,4864,5120,5376,5632,5888,6144,6400,6656,8192))]:
    for m in ms:
        for typ in ('uniform','biased'):
            cases[f'{typ}/{model}-{m}']=(model,m,typ,None)
def call(model,m,typ,path):
    data=skew(model,m,891591+m) if typ=='biased' else None
    return compare(model,m,opts(model,m),14,1231162,data,True)
if '--warm' in sys.argv:
    i=sys.argv.index('--warm')
    j,n=map(int,sys.argv[i+1:i+3])
    for model,m in list(dict.fromkeys((a,b) for a,b,_,_ in cases.values()))[j::n]:
        warm(model,m,list(opts(model,m).values()))
else:
    run_file(B/'combo.jsonl',dict(bench.metadata(),files=backend(launch)),cases,call)
