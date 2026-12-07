"""
Day 3: train GPT-2 on tinyshakespeare.

Run from mlsys-month/:
  # 1. sanity: overfit one batch (loss -> ~0)
  python 00_bridge/train_gpt2.py --init scratch --overfit --steps 200
  # 2. small model from scratch on MPS
  python 00_bridge/train_gpt2.py --init scratch --n_layer 6 --n_head 6 --n_embd 384 --steps 2000
  # 3. prove the 124M path: fine-tune pretrained GPT-2 for a few hundred steps
  python 00_bridge/train_gpt2.py --init gpt2 --B 4 --T 256 --steps 300 --lr 1e-4

The tokens/sec you get here is the first row of Week 1's speedup table.
"""
import argparse
import math
import os
import time

import torch

from mlsys.data import DataLoaderLite
from mlsys.gpt import GPT, GPTConfig


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--init", choices=["scratch", "gpt2"], default="scratch")
    p.add_argument("--n_layer", type=int, default=12)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--n_embd", type=int, default=768)
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--overfit", action="store_true", help="reuse the first batch every step (sanity check)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", default="checkpoints/00_bridge")
    p.add_argument("--device", default=None)
    p.add_argument("--save_optim", action="store_true", help="also save AdamW state (2x model size on disk)")
    return p.parse_args()


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    """GPU work is async: wait for it before reading the clock, or step times are fiction."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def evaluate(model: GPT, val_loader: DataLoaderLite, eval_iters: int, device: str) -> float:
    """
    Mean val loss over eval_iters batches.
    TODO: model.eval(); val_loader.reset() (same batches every eval -> comparable numbers);
          loop: next_batch -> .to(device) -> loss.item(); model.train(); return mean.
    """
    model.eval()
    val_loader.reset()
    losses = []
    for step in range(eval_iters):
        x, y = val_loader.next_batch()
        x = x.to(device)
        y = y.to(device)
        logits, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)  # plain float


def main():
    args = get_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    print(f"device {device} | args {vars(args)}")

    # ---- model ----
    # TODO: if args.init == "gpt2": model = GPT.from_pretrained("gpt2")
    #       else: model = GPT(GPTConfig(n_layer=..., n_head=..., n_embd=...))   (block_size must be >= args.T)
    if args.init == "gpt2":
        model = GPT.from_pretrained("gpt2")
    else:
        model = GPT(GPTConfig(n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd))
    assert model.config.block_size >= args.T
    # TODO: model.to(device); print param count in millions
    model.to(device)
    print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    # ---- data ----
    # TODO: train_loader / val_loader = DataLoaderLite(args.B, args.T, 'train' / 'val')
    train_loader = DataLoaderLite(args.B, args.T, 'train')
    val_loader = DataLoaderLite(args.B, args.T, 'val')
    # TODO: if args.overfit: grab ONE batch now and reuse it every step
    if args.overfit:
        x, y = train_loader.next_batch()
        x = x.to(device)
        y = y.to(device)


    # ---- optimizer ----
    # TODO: torch.optim.AdamW(model.parameters(), lr=args.lr)   (fancier optimizer setup is Week 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # ---- loop ----
    # for step in range(args.steps):
    #   TODO: eval every eval_interval steps and on the last step (skip in --overfit mode) -> print val loss
    #   TODO: t0 = time.time()
    #   TODO: x, y = batch .to(device); logits, loss = model(x, y)
    #   TODO: optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    #   TODO: sync(device); dt = time.time() - t0; tok_per_sec = B*T / dt
    #   TODO: print(f"step {step:5d} | loss {loss.item():.4f} | {dt*1000:.0f} ms | {tok_per_sec:,.0f} tok/s")
    #   Hint: the first few steps are slow (warmup); report steady-state tok/s, not step 0.
    last_val = None
    tok_per_sec_hist = []
    for step in range(args.steps):
        if step % args.eval_interval == 0 or step == args.steps - 1:
            if not args.overfit:
                last_val = evaluate(model, val_loader, args.eval_iters, device)
                print(f"step {step}: val loss = {last_val:.4f}")
        t0 = time.time()
        if not args.overfit:
            x, y = train_loader.next_batch()
            x = x.to(device)
            y = y.to(device)
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        sync(device)
        dt = time.time() - t0
        tok_per_sec = args.B*args.T / dt
        tok_per_sec_hist.append(tok_per_sec)
        print(f"step {step:5d} | loss {loss.item():.4f} | {dt*1000:.0f} ms | {tok_per_sec:,.0f} tok/s")

    # ---- checkpoint ----
    # TODO: os.makedirs(args.out, exist_ok=True)
    #       torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
    #                   "config": vars(model.config), "step": args.steps, "val_loss": last_val,
    #                   "args": vars(args)}, f"{args.out}/{run_name}_step{args.steps}.pt")
    #       run_name e.g. f"{args.init}-{args.n_layer}L" ; skip saving in --overfit mode
    steady = tok_per_sec_hist[10:] or tok_per_sec_hist   # drop warmup steps
    print(f"steady-state: {sum(steady)/len(steady):,.0f} tok/s (mean over {len(steady)} steps) | final val loss {last_val}")

    if args.overfit:
        return
    os.makedirs(args.out, exist_ok=True)
    cfg = model.config
    run_name = f"{args.init}-{cfg.n_layer}L-{cfg.n_embd}C"
    path = os.path.join(args.out, f"{run_name}_step{args.steps}.pt")
    ckpt = {
        # raw state_dict keeps wte/lm_head as ONE shared storage on disk (a .cpu() copy per key would
        # duplicate the token embedding). Load anywhere with torch.load(path, map_location="cpu").
        "model": model.state_dict(),
        "config": vars(cfg),          # GPTConfig fields -> GPT(GPTConfig(**ckpt["config"])) to rebuild
        "step": args.steps,
        "val_loss": last_val,
        "args": vars(args),
    }
    if args.save_optim:
        ckpt["optimizer"] = optimizer.state_dict()  # load with map_location if resuming on another device
    torch.save(ckpt, path)
    print(f"saved {path} ({os.path.getsize(path)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
