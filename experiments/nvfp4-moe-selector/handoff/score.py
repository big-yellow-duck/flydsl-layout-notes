import sys,json
from statistics import median
from pathlib import Path
args=sys.argv[1:]
name=args.pop(0) if args else 'gates2'
f=Path(__file__).parent/(name+'.jsonl')
h,*cs=map(json.loads,f.open()); result={}
for c in cs:
 model=c['model']
 if args and model not in args:continue
 t={k:median(v) for k,v in c['us'].items()}
 first=next(iter(t)); orig=t[first]
 saved=[100*(1-u/orig) for u in t.values()]
 p=','.join(f'{k[1:] if k.startswith("g") else k}={v:.1f}' for k,v in list(zip(t,saved))[1:])
 lab=c['case'].split('/')[0]
 result.setdefault((model,c['m']),[]).append(f'{lab[0] if lab in ("biased","uniform") else "r"}({p})')
for k,v in result.items():print(*k,*v)
