import sys,os
from pathlib import Path
sys.path.insert(0,str(Path('../flydsl-layout-notes/experiments/nvfp4-moe-selector').resolve()))
from sweep import bench,torch,candidates,preset
from baseline import launch
@torch.inference_mode()
def warm(model,t,variants):
    h,i,e,s = bench.SHAPES[model]
    x=torch.empty((t,h),device='cuda',dtype=torch.bfloat16)
    ids=torch.full((t,s),-1,device='cuda',dtype=torch.int32)
    def proj(n,k):
        return torch.empty((e,n,k//2),dtype=torch.uint8,device='cuda'),torch.empty((e,n,k//16),dtype=torch.uint8,device='cuda'),torch.ones(e,device='cuda')
    w1,s1,g1=proj(2*i,h)
    w2,s2,g2=proj(h,i)
    act={}
    if model=='Gemma4':act=dict(activation=launch.MoEActivation.GELU_TANH)
    if model=='Inkling':act=dict(activation=launch.MoEActivation.SITU,situ_beta=7.,situ_linear_beta=7.)
    for mod,key in variants:
        with preset(mod,key):
            plan=mod.workspace_plan(t,s,e,h,i)
            buffers=[x.new_empty(size) for size in plan.shapes]
            mod.moe_nvfp4(x,w1,w2,s1,s2,g1,g2,ids.float(),ids,torch.empty_like(x),*buffers,**act)
            torch.cuda.synchronize()
        print(model,t,mod.__package__,key,flush=True)
if __name__=='__main__':
    for j in range(14):
        t=1<<j
        warm(sys.argv[1],t,[(launch,key) for key in candidates(t)])
