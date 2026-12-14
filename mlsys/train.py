"""
Training-step plumbing (Week 1, Day 5): the optimizer, the LR schedule, and one forward/backward
over k micro-batches (gradient accumulation). bench.py uses all three for every rung, so the ladder
times a real GPT-2 training step (decay groups + clipping + schedule), not a toy one.

Written by Claude. Your two lines (the concepts) are marked "TODO (Day 5, you)":
  1. configure_optimizers: the decay / no-decay split rule (decide by p.dim()).
  2. forward_backward:     the division of the loss by the number of accumulation steps.
✅ check: pytest -q -s tests/test_train.py     (fails until both lines are right)
"""
import math

import torch


def configure_optimizers(model: torch.nn.Module, weight_decay: float, lr: float,
                         betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
                         fused: bool = False, verbose: bool = True) -> torch.optim.AdamW:
    """
    AdamW with two parameter groups, GPT-3 style (betas 0.9/0.95, eps 1e-8, weight decay 0.1):
      - "decay":    the weights of the matmuls and the embeddings (wte, wpe, every Linear weight)
      - "no decay": biases and LayerNorm gains/biases
    Why the split (concept 1): decay pulls a weight towards 0. That is a sensible prior for a big
    weight matrix (it limits how much any one direction can grow), but a LayerNorm gain of 0 or a bias
    pulled to 0 has no regularising meaning, it just fights the model.

    fused=False -> PyTorch's default, the "foreach" implementation on CUDA (several passes over memory).
    fused=True  -> one kernel per group of tensors that does the whole update in one pass (rung R6).
    The math is identical; only the memory traffic differs (see notes, Day 5 predictions).
    """
    # named_parameters() lists the tied wte / lm_head tensor ONCE, so nothing is updated twice.
    param_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}

    # TODO (Day 5, you): the split rule, two lines. Decide by p.dim():
    #   which tensors are matrices (matmul and embedding weights) and which are vectors
    #   (biases, LayerNorm weight and bias)? Matrices get decay, vectors don't.
    decay_params = [p for n,p in param_dict.items() if p.dim() >= 2]     # <- replace with a list comprehension over param_dict
    nodecay_params = [p for n,p in param_dict.items() if p.dim() < 2]   # <- replace with a list comprehension over param_dict

    assert len(decay_params) + len(nodecay_params) == len(param_dict), \
        "every parameter must be in exactly one group (did you write the two lines above?)"
    if verbose:
        n_d, n_nd = sum(p.numel() for p in decay_params), sum(p.numel() for p in nodecay_params)
        print(f"[optim] decay: {len(decay_params)} tensors, {n_d:,} params | "
              f"no decay: {len(nodecay_params)} tensors, {n_nd:,} params | fused={fused}")
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    # fused=None lets PyTorch pick its default (foreach on CUDA); fused=True forces the one-pass kernel.
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=True if fused else None)


def get_lr(it: int, max_lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    """
    Linear warmup for warmup_steps, then cosine decay from max_lr down to min_lr at max_steps,
    then flat at min_lr (concept 4). `it` counts optimizer steps from 0.
    Warmup exists because Adam's v (the squared-gradient average) is a poor estimate in the first
    steps, so the very first updates can be badly scaled; a small LR keeps them harmless.
    """
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps        # it=0 -> max_lr/warmup, never exactly 0
    if it >= max_steps:
        return min_lr
    ratio = (it - warmup_steps) / max(1, max_steps - warmup_steps)   # 0 -> 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))                  # 1 -> 0
    return min_lr + coeff * (max_lr - min_lr)


def forward_backward(model, loader, grad_accum: int, device: str, amp_dtype=None, scaler=None) -> torch.Tensor:
    """
    One optimizer step's worth of gradient: grad_accum micro-batches of (B, T) each, gradients
    summed into .grad by repeated backward() calls (concept 5). The caller zeroes the gradients
    before and clips + steps after. Returns the mean loss over the micro-batches (detached), which
    is what you'd get from one big batch of grad_accum * B sequences.
    """
    loss_accum = torch.zeros((), device=device)
    for _ in range(grad_accum):
        x, y = loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
            with torch.profiler.record_function("forward"):
                _, loss = model(x, y)
        # TODO (Day 5, you): one line here. cross_entropy returns the MEAN over this micro-batch's
        #   tokens, but backward() ADDS gradients across calls. What must you do to `loss` so that
        #   the summed gradient equals the gradient of the mean over all grad_accum micro-batches?
        #   (understanding check 4; tests/test_train.py fails by a factor of grad_accum without it)
        loss = loss / grad_accum
        loss_accum += loss.detach()
        with torch.profiler.record_function("backward"):
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
    return loss_accum
