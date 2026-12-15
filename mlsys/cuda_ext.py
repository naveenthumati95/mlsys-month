"""
Build and time hand-written CUDA kernels from Python (Week 2).

    from mlsys.cuda_ext import load_cuda, bench_gpu_us, bench_wall_us, resource_usage
    ext = load_cuda("vec_add", "02_kernels/csrc/vec_add.cu", ["vec_add"])
    c = ext.vec_add(a, b, 256)

load_cuda compiles one .cu file with torch.utils.cpp_extension.load_inline. The .cu file holds both the
__global__ kernels and the host functions that launch them; every host function listed in `functions`
must be defined in the file as `torch::Tensor name(...) {` on one line, so its declaration can be found
for the Python binding. The build is cached per (name, source); editing the .cu file triggers a rebuild.

Two clocks, because a kernel has two costs:
- bench_gpu_us: GPU time between CUDA events around one call (triton.testing.do_bench, which also flushes
  L2 before each call so bandwidth numbers are DRAM numbers). This is the kernel's own runtime.
- bench_wall_us: wall-clock time per call for many calls back to back, then one sync. This includes the
  CPU side (Python → pybind → output allocation → launch). For tiny kernels this is the bigger number.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time

import torch

# Peak DRAM bandwidth (bytes/s) and fp32 FMA peak (FLOP/s, no tensor cores) per device name.
PEAK_BW = {"Tesla T4": 320e9, "NVIDIA A100-SXM4-80GB": 2.0e12, "NVIDIA A100-SXM4-40GB": 1.555e12}
PEAK_FP32 = {"Tesla T4": 8.1e12, "NVIDIA A100-SXM4-80GB": 19.5e12, "NVIDIA A100-SXM4-40GB": 19.5e12}


def _declarations(src: str, functions: list[str]) -> str:
    decls = []
    for fn in functions:
        m = re.search(rf"^\s*(torch::Tensor\s+{fn}\s*\([^)]*\))\s*\{{", src, re.MULTILINE)
        if not m:
            raise ValueError(f"host function `torch::Tensor {fn}(...) {{` not found on one line in the .cu file")
        decls.append(" ".join(m.group(1).split()) + ";")
    return "#include <torch/extension.h>\n" + "\n".join(decls)


def load_cuda(name: str, cu_path: str, functions: list[str], verbose: bool = False, extra_cuda_cflags=()):
    """Compile `cu_path` into a Python module exposing `functions`. First build: 1–3 min on Colab."""
    from torch.utils.cpp_extension import load_inline

    assert torch.cuda.is_available(), "CUDA kernels need an NVIDIA GPU (run this on the Colab T4)"
    # Compile only for this GPU's architecture (e.g. 7.5 on the T4): faster builds, exact ptxas info.
    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    src = open(cu_path).read()
    build_dir = os.path.expanduser(f"~/.cache/mlsys_ext/{name}")
    os.makedirs(build_dir, exist_ok=True)
    t0 = time.perf_counter()
    mod = load_inline(
        name=name,
        cpp_sources=_declarations(src, functions),
        cuda_sources=src,
        functions=functions,
        extra_cuda_cflags=["-O3", "--ptxas-options=-v", *extra_cuda_cflags],
        build_directory=build_dir,
        verbose=verbose,
    )
    print(f"[cuda_ext] {name}: loaded in {time.perf_counter() - t0:.1f} s (from {build_dir})")
    return mod


def resource_usage(mod) -> dict[str, dict[str, int]]:
    """
    Registers per thread and static shared memory per block for every kernel in a built module,
    read from the compiled binary with `cuobjdump -res-usage` (works on cached builds too).
    Returns {kernel_name: {"regs": int, "smem": int}}; empty if cuobjdump isn't available.
    """
    exe = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(exe):
        print("[cuda_ext] cuobjdump not found; skipping resource usage")
        return {}
    out = subprocess.run([exe, "-res-usage", mod.__file__], capture_output=True, text=True).stdout
    usage, fn = {}, None
    for line in out.splitlines():
        m = re.search(r"Function (\S+):", line)
        if m:
            fn = m.group(1)
            continue
        m = re.search(r"REG:(\d+).*SHARED:(\d+)", line)
        if m and fn:
            usage[_demangle(fn)] = {"regs": int(m.group(1)), "smem": int(m.group(2))}
            fn = None
    return usage


def _demangle(sym: str) -> str:
    if shutil.which("c++filt"):
        sym = subprocess.run(["c++filt", sym], capture_output=True, text=True).stdout.strip() or sym
    return sym.split("(")[0]


def bench_gpu_us(fn, warmup: int = 25, rep: int = 100) -> float:
    """Median GPU microseconds per call of fn(), measured with CUDA events (L2 flushed before each call)."""
    try:
        from triton.testing import do_bench

        return do_bench(fn, warmup=warmup, rep=rep, return_mode="median") * 1e3
    except ImportError:  # fallback: events around each call, no L2 flush
        for _ in range(10):
            fn()
        times = []
        for _ in range(50):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); e.synchronize()
            times.append(s.elapsed_time(e) * 1e3)
        return sorted(times)[len(times) // 2]


def bench_wall_us(fn, iters: int = 200) -> float:
    """Wall-clock microseconds per call: `iters` calls back to back, one sync at the end (Week 1 style)."""
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def gbps(nbytes: float, us: float) -> float:
    return nbytes / (us * 1e-6) / 1e9


def gflops(flops: float, us: float) -> float:
    return flops / (us * 1e-6) / 1e9
