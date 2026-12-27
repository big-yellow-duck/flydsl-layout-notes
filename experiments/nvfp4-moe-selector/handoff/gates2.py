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
def hybrid(n,cut,mode):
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
    return mod(f'gt{n}r{cut}m{mode}',edits)

def opts(model,m):
    h,i,e,k=bench.SHAPES[model]
    avg=m*k/e
    opts={'orig':(launch,None)}
    if avg<=100:opts['g48']=(longgate(48),'LONG')
    if h!=2048 and 40<=avg<=136:opts['g64']=(longgate(64),'LONG')
    if avg<=128 and (model=='Qwen3.8' or avg>64):opts['g96']=(longgate(96),'LONG')
    if avg>64:opts['g192']=(longgate(192),'LONG')
    opts['g96t48']=(hybrid(96,48,1),'LONG')
    if avg>64:opts['g192t48']=(hybrid(192,48,1),'LONG')
    return opts
cases={}
for model,ms in [('Qwen3.8',(1024,1536,1792,2048,2304,2432,2560,2816,3072,3328,3584,3840,4096,4352,4608,4864,5120,5632,6144,6400,6656,7168,7680,8192)),('Qwen4',(1792,2048,2560,4096,8192)),('Qwen3',(1024,1280,2048,4096,8192)),('Inkling',(768,896,1024,1280,1536,2048,4096,8192)),('Gemma4',(768,896,1024,1280,1536,2048,4096,8192))]:
    for m in ms:
        for typ in ('uniform','biased'):
            cases[f'{typ}/{model}-{m}']=(model,m,typ,None)
for label,model,m,path in traces():
    if model=='Qwen4' and m in (1827,1991,2342,4379,8027) or model=='Qwen3' and m>1500:
        cases[label]=(model,m,label,path)
def call(model,m,typ,path):
    data=load(path) if path else (skew(model,m,88167+m) if typ=='biased' else None)
    return compare(model,m,opts(model,m),12,423921,data,True)
if '--warm' in sys.argv:
    i=sys.argv.index('--warm')
    j,n=map(int,sys.argv[i+1:i+3])
    for model,m in list(dict.fromkeys((a,b) for a,b,_,_ in cases.values()))[j::n]:
        warm(model,m,list(opts(model,m).values()))
else:
    run_file(B/'gates2.jsonl',dict(bench.metadata(),files=backend(launch)),cases,call)
