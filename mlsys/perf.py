"""
Perf utilities for Week 1 (and later weeks): honest timing, FLOPs/token, MFU, peak memory.

Everything a benchmark row needs lives here so 01_perf/bench.py stays a thin loop.
Learning targets are the TODOs (flops_per_token, mfu, StepTimer, MemTracker). The plumbing
at the bottom (device/git info, CSV append) is given: it isn't the point of the week.

Shape/symbol legend: L n_layer, C n_embd, V vocab_size, T sequence length, N param count.
"""
from __future__ import annotations

import csv
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime

import torch

# Dense peak FLOP/s used as the MFU denominator: ONE number per device, always the 16-bit
# tensor-core peak on NVIDIA (nanoGPT convention), so MFU reads as "fraction of the hardware"
# for every rung, including the fp32 ones (which will look small: that's the point).
PEAK_FLOPS = {
    "Tesla T4": 65e12,                 # fp16 tensor core, dense (no bf16, no TF32 on Turing)
    "NVIDIA A100-SXM4-80GB": 312e12,   # bf16 dense
    "NVIDIA A100-SXM4-40GB": 312e12,
    "NVIDIA A100 80GB PCIe": 312e12,
    "NVIDIA H100 80GB HBM3": 989e12,   # H100 SXM, bf16 dense (not the 2x "with sparsity" number)
    "NVIDIA H100 PCIe": 756e12,
    # TODO (Day 1): your Mac's GPU fp32 peak. Look up your chip once (e.g. Apple's spec page or
    # a reputable benchmark site) and fill it in. Key must match device_name() on your Mac.
    "mps": 4.3e12,
}


# ----------------------------------------------------------------------------- timing

def sync(device: str) -> None:
    """GPU work is async: block until queued kernels finish before reading the clock."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


class StepTimer:
    """
    Wall-clock time per training step, with a device sync on both ends.

    Usage:
        timer = StepTimer(device)
        for step in range(n):
            timer.start()
            ...one training step...
            ms = timer.stop()          # also appended to timer.times_ms
        timer.median_ms(skip=warmup)   # robust steady-state number

    Why median, not mean: Colab/MPS steps have outliers (allocator growth, thermal blips, another
    process). One 3x outlier in 20 steps moves the mean ~10%; the median doesn't care.
    """

    def __init__(self, device: str):
        self.device = device
        self.times_ms: list[float] = []
        self._t0: float | None = None

    def start(self) -> None:
        # TODO: sync first (so the previous step's queued work doesn't leak into this one),
        #       then record time.perf_counter()  (not time.time(): perf_counter is monotonic + high-res)
        sync(self.device)
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        # TODO: sync, compute elapsed ms since start(), append to self.times_ms, return it
        assert self._t0 is not None, "Call start() before stop()"
        sync(self.device)
        end = time.perf_counter()
        ms = (end - self._t0) * 1000
        self.times_ms.append(ms)
        return ms

    def median_ms(self, skip: int = 0) -> float:
        # TODO: median of self.times_ms[skip:] (assert there's at least one sample left)
        samples = self.times_ms[skip:]
        assert len(samples) > 0, "No samples available"
        return statistics.median(samples)


# ----------------------------------------------------------------------------- FLOPs / MFU

def flops_per_token(n_layer: int, n_embd: int, vocab_size: int, T: int) -> float:
    """
    Training FLOPs per token (forward + backward) for our GPT, counting MATMULS only.

    Build it up (do it on paper first, closed book, in 01_perf/notes.md §1):
      - per layer, forward, weight matmuls: c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj
        (a (1, in) @ (in, out) matmul costs 2*in*out FLOPs per token)
      - per layer, forward, attention: q @ k^T and att @ v. Per token, each query attends to T keys
        (our hand-written attention computes the full T x T, mask or not: count it all)
      - lm_head forward
      - embedding lookups (wte, wpe): how many FLOPs is a gather?
      - backward ≈ 2x forward (grad wrt inputs + grad wrt weights) -> total = 3x forward
    Then compare with the "6N" rule of thumb: which params does 6N count that cost no matmul,
    and what does it miss entirely?

    Returns a float (FLOPs per token). Checked against torch's FlopCounterMode in tests/test_perf.py.
    """
    # TODO
    # FLOPs/token = L·(72C² + 12TC) + 6CV
    flops = (n_layer * (72*n_embd*n_embd + 12*T*n_embd)) + (6*n_embd*vocab_size)
    return flops

def mfu(tokens_per_sec: float, flops_per_tok: float, peak_flops: float | None) -> float | None:
    """
    Model FLOPs Utilization = achieved model FLOP/s / hardware peak FLOP/s, in [0, 1].
    Return None if peak_flops is None (unknown device), so the CSV gets an empty cell, not a crash.
    """
    # TODO (one line + the None case)
    return ((tokens_per_sec * flops_per_tok) / peak_flops) if peak_flops is not None else None


# ----------------------------------------------------------------------------- memory

class MemTracker:
    """
    Peak memory during the timed steps, in bytes.

    CUDA: exact. reset_peak_memory_stats() at start(), max_memory_allocated() at peak().
    MPS:  there is NO peak counter. Call sample() at the point of highest memory (right after
          forward, before backward frees activations... is that really the peak? think about
          when activations, grads and Adam states all coexist) and keep the max of
          torch.mps.driver_allocated_memory(). Treat it as approximate (driver memory includes
          the allocator's cache, so it overestimates what tensors actually use).
    CPU:  return None (not worth it).
    """

    def __init__(self, device: str):
        self.device = device
        self._mps_peak = 0

    def start(self) -> None:
        # TODO: CUDA -> torch.cuda.reset_peak_memory_stats(); MPS -> reset self._mps_peak
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        elif self.device == "mps":
            self._mps_peak = 0

    def sample(self) -> None:
        # TODO: MPS only: self._mps_peak = max(self._mps_peak, torch.mps.driver_allocated_memory())
        #       (no-op on CUDA/CPU)
        if self.device == "mps":
            self._mps_peak = max(self._mps_peak, torch.mps.driver_allocated_memory())

    def peak(self) -> int | None:
        # TODO: CUDA -> torch.cuda.max_memory_allocated(); MPS -> self._mps_peak; else None
        if self.device.startswith("cuda"):
            return torch.cuda.max_memory_allocated()
        elif self.device == "mps":
            return self._mps_peak
        return None


# ----------------------------------------------------------------------------- plumbing (given)

def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_name(device: str) -> str:
    """'Tesla T4', 'NVIDIA A100-SXM4-80GB', ... on CUDA; 'mps' / 'cpu' otherwise."""
    if device.startswith("cuda"):
        return torch.cuda.get_device_name()
    return device


def peak_flops_for(device: str) -> float | None:
    name = device_name(device)
    if name in PEAK_FLOPS:
        return PEAK_FLOPS[name]
    # Day 6: cloud GPUs come with many name variants (A100-PCIE-40GB, H100 NVL, ...), so fall back on the family.
    if "A100" in name:
        return 312e12
    if "H100" in name:
        return 756e12 if "PCIe" in name else 989e12
    print(f"[perf] no PEAK_FLOPS entry for {name!r}: MFU will be empty. Add it to mlsys/perf.py.")
    return None


def git_commit() -> str:
    """Short hash + '-dirty' if there are uncommitted changes. 'nogit' outside a repo."""
    try:
        q = dict(stderr=subprocess.DEVNULL)
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, **q).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], **q) != 0
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "nogit"


def run_info(device: str) -> dict:
    """The columns every results row starts with."""
    return {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "commit": git_commit(),
        "device": device_name(device),
        "torch": torch.__version__,
        "host": platform.node()[:20],
    }


def append_csv(path: str, row: dict) -> None:
    """Append one row; write the header if the file is new. Columns = row's keys (keep them stable)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[perf] appended row to {path}")


if __name__ == "__main__":
    # ✅ quick check (no model): python -m mlsys.perf
    dev = pick_device()
    print(run_info(dev))
    t = StepTimer(dev)
    for _ in range(5):
        t.start(); time.sleep(0.01); t.stop()
    assert 9 < t.median_ms() < 30, t.times_ms
    f = flops_per_token(12, 768, 50257, 1024)
    print(f"124M @ T=1024: {f/1e6:.1f} MFLOPs/token  (compare with your notes.md §1 number)")
    print("MFU of 100k tok/s on an A100:", mfu(100_000, f, 312e12))
    assert mfu(1.0, 1.0, None) is None
    print("perf OK")
