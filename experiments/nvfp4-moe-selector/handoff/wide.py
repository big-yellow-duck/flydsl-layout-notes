from helpers import *
from routes import skew
from functools import cache

@cache
def longgate(n):
    edits={'config':[('return 128 if fits_gate else 96',f'return {n}')],
           'schedule':[('HEIGHT = gate_rows(R, E)',f'HEIGHT = {n}')]}
    if n>=192: edits["cooperative"]=[("4 if height == 128 else 2","4 if height >= 128 else 2")]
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
    return mod(f'longgate{n}',edits)

@cache
def longdown(rows,tail):
    return mod(f'longdown{rows}_{tail}',{
      'workspace':[('        return BLOCK\n',f'        return {rows}\n')],
      'schedule':[('BM == BLOCK',f'BM == {rows}'),('last <= TAIL_ROWS',f'last <= {tail}')],
      'launch':[('(tiles, total, BLOCK)',f'(tiles, total, {rows})'),('total[3:], TAIL_ROWS','total[3:], '+str(tail))]})
from routes import traces,load
def opts(model,m):
    h,i,e,k=bench.SHAPES[model]
    avg=m*k/e
    var={'long':(launch,None)}
    if avg<=128 and h!=2048:var['g64']=(longgate(64),'LONG')
    if avg<=128:var['g96']=(longgate(96),'LONG')
    var['g192']=(longgate(192),'LONG')
    if model=='Qwen3.8' and m<=4800:
        for tail in (32,64):var[f'd96_{tail}']=(longdown(96,tail),'LONG')
    return var
cases={}
for model,ms in [('Qwen3.8',(3456,3840,4096,4352,4608,5120,6400,6912,7680,8192)),('Qwen4',(3072,4096,4608,5120,6144,7168,8192)),('Qwen3',(2048,2304,2560,3072,3584,4096,4608,5120,6144,7168,8192)),('Inkling',(3072,4096,5632,6144,7168,8192)),('Gemma4',(3072,4096,5632,6144,7168,8192))]:
    for m in ms:
        for typ in ('uniform','biased'):
            cases[f'{typ}/{model}-{m}']=(model,m,typ,None)
for label,model,m,path in traces():
    if model=='Qwen4' and m>=3786 or model=='Qwen3' and m>3000:
        cases[label]=(model,m,label,path)
def call(model,m,typ,path):
    data=load(path) if path else (skew(model,m,789792+m) if typ=='biased' else None)
    return compare(model,m,opts(model,m),16,348592,data,True)
if '--warm' in sys.argv:
    i=sys.argv.index('--warm')
    j,n=map(int,sys.argv[i+1:i+3])
    for model,m in list(dict.fromkeys((a,b) for a,b,_,_ in cases.values()))[j::n]:
        warm(model,m,list(opts(model,m).values()))
else:
    run_file(B/'wide.jsonl',dict(bench.metadata(),files=backend(launch)),cases,call)
