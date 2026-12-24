from pathlib import Path
import sys
sys.path.insert(0,str(Path('../flydsl-layout-notes/experiments/nvfp4-moe-selector').resolve()))
from sweep import compare,show
from outcomes import totals
from routes import skew
from baseline import launch
from next import launch as candidate

for model,m in [('Qwen3.8',4096),('Qwen3.8',8192),('Qwen3.8',3328),('Qwen3.8',2305),('Gemma4',2048),('Inkling',64),('Qwen3',512),('Qwen4',256)]:
    row=compare(model,m,{'before':(launch,None),'after':(candidate,None)},6,769821,skew(model,m,m+76138),True,True,True)
    for name,cfg in row['layouts'].items():assert totals(row['counts'],cfg)==row['totals'].get(name)
    print('check',model,m,row['totals'],row['relative_l2']['after'],flush=True)
    show(row)
