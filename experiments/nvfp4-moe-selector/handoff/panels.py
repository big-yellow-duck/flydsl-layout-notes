from helpers import *
from functools import cache

@cache
def panel(n,proj=None,bn=64,bk=64):
    edits={'config':[('return 128 if fits_gate else 96',f'return {n}')],
           'schedule':[('HEIGHT = gate_rows(R, E)',f'HEIGHT = {n}')]}
    if proj:
        pred='ACT != DOWN' if proj=='g' else 'ACT == DOWN and BM == 64'
        bm=n if proj=='g' else 64
        nt=(4 if bm==128 else 2)*bn
        steps=bk//16
        assert bm*steps%nt==bn*steps%nt==0
        assert (bm+(2 if proj=='g' else 1)*bn)*(bk+8)*2<=65536
        edits['cooperative']=[
            ('    BN = BLOCK', f'    BN = {bn} if {pred} else BLOCK'),
            ('    BK = BLOCK', f'    BK = {bk} if {pred} else BLOCK')]
    return mod(f'panel{n}{proj or "ref"}n{bn}k{bk}',edits)

def opts(model,m,schedule):
    h,i,e,k=bench.SHAPES[model]
    n=96 if m*k>128*e else (128 if h==2048 else 64)
    var={'ref':(panel(n),'LONG')}
    for proj in ('g','d'):
        height=n if proj=='g' else 64
        for bn,bk in [(32,64),(128 if height!=96 else 96,64),(64,32),(64,128)]:
            if height==128 and bk!=64:continue
            var[f'{proj}{bn}x{bk}']=(panel(n,proj,bn,bk),'LONG')
    return var
cases=[]
for model in bench.SHAPES:
    for m in ([4096,8192] if model in ('Qwen4','Qwen3.8') else [2048,8192]):cases.append((model,m,'LONG'))
run('panels',opts,cases,16,24813,True)
