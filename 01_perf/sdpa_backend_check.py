"""
Week 1 Day 4, check 4: which SDPA kernel can this GPU run, and which one does PyTorch pick by default?
Run on the T4:  python 01_perf/sdpa_backend_check.py
Expected on a T4 (sm75): FLASH fails (needs sm80+), EFFICIENT and MATH work, default picks EFFICIENT.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

assert torch.cuda.is_available(), "run this on the GPU"
print(torch.cuda.get_device_name(), "sm", torch.cuda.get_device_capability())
q = torch.randn(4, 12, 1024, 64, device="cuda", dtype=torch.float16)

for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
    try:
        with sdpa_kernel(be):
            F.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.cuda.synchronize()
        print(f"{be.name:20s} OK")
    except RuntimeError as e:
        print(f"{be.name:20s} FAILED: {str(e).splitlines()[0][:140]}")

# Which kernel does the DEFAULT dispatcher launch? Read the GPU kernel names.
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    F.scaled_dot_product_attention(q, q, q, is_causal=True)
    torch.cuda.synchronize()
names = {e.key for e in prof.key_averages() if e.device_type.name == "CUDA"}
print("default SDPA launched:", sorted(names))
