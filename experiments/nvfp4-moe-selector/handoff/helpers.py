import sys,itertools,os,importlib.util,shutil
from pathlib import Path
B=Path(__file__).resolve().parent
P=Path('../flydsl-layout-notes/experiments/nvfp4-moe-selector').resolve()
sys.path.insert(0,str(P))
from sweep import *
from warm import warm
from baseline import launch, workspace

def mod(name,updates={}):
    directory=B/name
    directory.mkdir(exist_ok=True)
    for f in (B/'baseline').glob('*.py'):
        s=f.read_text()
        for old,new in updates.get(f.stem,[]):
            assert old in s,(name,f.stem,old)
            s=s.replace(old,new)
        path=directory/f.name
        if not path.exists():
            tmp=path.with_suffix('.'+str(os.getpid()))
            tmp.write_text(s)
            tmp.replace(path)
        else:assert path.read_text()==s,(name,path)
    return __import__(name+'.launch',fromlist=['launch'])

def run(folder,variants_fn,cases,rounds=20,seed_offset=0,replay=False,independent=False):
    meta=dict(bench.metadata(),rounds=rounds,seed_offset=seed_offset)
    files={}
    todo={}
    for model,m,schedule in cases:
        variants=variants_fn(model,m,schedule)
        if len(variants)==1:continue
        name=f'{model}-{m}-{schedule}'
        todo[name]=(model,m,variants,rounds,seed_offset,None,replay,independent)
        for label,(module,sch) in variants.items():files[module.__package__]=backend(module)
    if '--warm' in sys.argv:
        i=sys.argv.index('--warm')
        j,n=map(int,sys.argv[i+1:i+3])
        for key in list(todo)[j::n]:
            model,m,variants=todo[key][:3]
            warm(model,m,list(variants.values()))
    else:
        run_file(B/(folder+'.jsonl'),dict(meta,files=files),todo,compare)

def schedule(model,m):
    h,i,e,k=bench.SHAPES[model]
    return launch.workspace_plan(m,k,e,h,i).schedule.name
