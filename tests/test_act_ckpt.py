"""
Activation checkpointing in mlsys/gpt.py (GPTConfig.act_ckpt) must change memory, never the math.
CPU, fp32, a tiny GPT, a few seconds.   Run:  pytest -q tests/test_act_ckpt.py

1. Same loss and same gradients as act_ckpt="none" (recomputation replays the exact same ops).
2. It really recomputes: fewer bytes are saved for backward (caught with saved_tensors_hooks).
3. Outside training (eval mode or no_grad) the forward still works and gives the same logits.
"""
import pytest
import torch

from mlsys.gpt import GPT, GPTConfig

B, T = 2, 64


def _cfg(attn: str, ckpt: str) -> GPTConfig:
    return GPTConfig(block_size=T, vocab_size=101, n_layer=3, n_head=4, n_embd=64, attn_impl=attn, act_ckpt=ckpt)


def _model(attn: str, ckpt: str) -> GPT:
    torch.manual_seed(0)  # same init for every act_ckpt value
    return GPT(_cfg(attn, ckpt))


def _batch():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 101, (B, T), generator=g), torch.randint(0, 101, (B, T), generator=g)


def _saved_bytes(m: GPT) -> int:
    """Bytes saved for backward by one forward, deduplicated by storage, parameters and non-floats skipped."""
    params = {p.untyped_storage().data_ptr() for p in m.parameters()}
    seen = {}

    def pack(t):
        st = t.untyped_storage()
        if t.is_floating_point() and st.data_ptr() not in params:
            seen[st.data_ptr()] = st.nbytes()
        return t

    x, y = _batch()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        m(x, y)
    return sum(seen.values())


@pytest.mark.parametrize("attn", ["manual", "sdpa"])
@pytest.mark.parametrize("ckpt", ["attn", "full"])
def test_same_loss_and_grads(attn, ckpt):
    ref, m = _model(attn, "none"), _model(attn, ckpt)
    x, y = _batch()
    _, loss_ref = ref(x, y)
    _, loss = m(x, y)
    loss_ref.backward()
    loss.backward()
    assert torch.allclose(loss, loss_ref, atol=1e-6, rtol=0), f"loss {loss.item()} vs {loss_ref.item()}"
    for (n, p), (_, p_ref) in zip(m.named_parameters(), ref.named_parameters()):
        assert p.grad is not None, f"{n} has no gradient"
        diff = (p.grad - p_ref.grad).abs().max().item()
        assert diff < 1e-6, f"{n}: max abs grad diff {diff:.2e}"


def test_attn_ckpt_drops_the_scores():
    """Manual attention: with act_ckpt='attn' the (B, nh, T, T) softmax output of every layer is no longer saved."""
    cfg = _cfg("manual", "attn")
    scores = cfg.n_layer * B * cfg.n_head * T * T * 4
    none, att = _saved_bytes(_model("manual", "none")), _saved_bytes(_model("manual", "attn"))
    assert att <= none - 0.9 * scores, \
        f"saved {att:,} B with act_ckpt='attn' vs {none:,} B without: the core is not being checkpointed"


@pytest.mark.parametrize("attn", ["manual", "sdpa"])
def test_full_ckpt_saves_little(attn):
    """With act_ckpt='full' nothing inside the blocks is saved for backward."""
    none, full = _saved_bytes(_model(attn, "none")), _saved_bytes(_model(attn, "full"))
    assert full < 0.3 * none, f"saved {full:,} B with act_ckpt='full' vs {none:,} B without: blocks are not checkpointed"


@pytest.mark.parametrize("ckpt", ["attn", "full"])
def test_inference_unchanged(ckpt):
    ref, m = _model("manual", "none"), _model("manual", ckpt)
    x, _ = _batch()
    for mode in ("eval", "no_grad"):
        ref.train(mode != "eval"); m.train(mode != "eval")
        with torch.no_grad() if mode == "no_grad" else torch.enable_grad():
            a, _ = ref(x)
            b, _ = m(x)
        assert torch.allclose(a, b, atol=1e-6), f"{mode}: logits differ"
