import torch
from flash_attn.cute.interface import flash_attn_func
torch.manual_seed(42)
for sq, sk, sv in [(1,1,1),(.25,.5,.25)]:
    q,k,v = [(torch.randn(1, n, 2, 256, device='cuda')/s).to(torch.float8_e4m3fn)
             for n,s in [(257,sq),(389,sk),(389,sv)]]
    a,b,c = [t.float().transpose(1,2)*s for t,s in zip((q,k,v),(sq,sk,sv))]
    torch.backends.cuda.matmul.allow_tf32=False
    scores=(a@b.transpose(-1,-2))/16
    ref=(scores.masked_fill(torch.ones_like(scores,dtype=torch.bool).triu(133),-torch.inf).softmax(-1)@c).transpose(1,2)
    for adjust in (False,True):
        o=flash_attn_func(q,k,v,causal=True,pack_gqa=False,num_splits=1,softmax_scale=(sq*sk if adjust else 1)/16)[0].float()
        if adjust:
            o*=sv
        print(sq,sk,sv,adjust,((o-ref).norm()/ref.norm()).item())
