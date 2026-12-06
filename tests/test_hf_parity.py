"""
Checkpoint A: our GPT matches HF GPT2LMHeadModel.

Run:  pytest -q -s tests/test_hf_parity.py
Order matters when debugging: shapes -> keys -> logits -> greedy.
All comparisons on CPU in fp32 with both models in eval().
"""
import pytest
import torch

from mlsys.gpt import GPT, GPTConfig

ATOL = 1e-4
MASK_KEYS = (".attn.bias", ".attn.masked_bias")


@pytest.fixture(scope="module")
def models():
    from transformers import GPT2LMHeadModel
    hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    me = GPT.from_pretrained("gpt2").eval()
    return me, hf


def test_shapes_random_init():
    """No download needed. Fails here = bug in the model itself, not loading."""
    cfg = GPTConfig(block_size=64, vocab_size=100, n_layer=2, n_head=4, n_embd=32)
    m = GPT(cfg)
    idx = torch.randint(0, 100, (2, 8))
    logits, loss = m(idx, idx)
    assert logits.shape == (2, 8, 100)
    assert loss.ndim == 0
    assert m(idx)[1] is None


def test_state_dict_keys_match_hf(models):
    me, hf = models
    mine = set(me.state_dict())
    theirs = {k for k in hf.state_dict() if not k.endswith(MASK_KEYS)}
    assert mine == theirs, f"only mine: {sorted(mine - theirs)[:5]}  only HF: {sorted(theirs - mine)[:5]}"


@pytest.mark.parametrize("B,T", [(2, 16), (1, 1000)])
def test_logits_match_hf(models, B, T):
    me, hf = models
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 50257, (B, T), generator=g)
    with torch.no_grad():
        a = me(idx)[0]
        b = hf(idx).logits
    diff = (a - b).abs().max().item()
    print(f"\n  B={B} T={T}  max abs diff {diff:.2e}")
    assert a.shape == b.shape
    assert torch.allclose(a, b, atol=ATOL), f"max abs diff {diff:.2e} > {ATOL}"


def test_greedy_matches_hf(models):
    """20 argmax tokens from our model must equal HF generate(do_sample=False)."""
    import tiktoken
    me, hf = models
    enc = tiktoken.get_encoding("gpt2")
    idx = torch.tensor([enc.encode("Hello, I'm a language model,")])
    with torch.no_grad():
        ours = idx
        for _ in range(20):
            logits = me(ours)[0]
            ours = torch.cat([ours, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        theirs = hf.generate(idx, attention_mask=torch.ones_like(idx), max_new_tokens=20,
                             do_sample=False, pad_token_id=50256)
    print("\n  ours:  ", enc.decode(ours[0].tolist()))
    assert torch.equal(ours, theirs), enc.decode(theirs[0].tolist())


# Debug helper when logits don't match (not a test): compare layer by layer.
#   out = hf(idx, output_hidden_states=True)
#   out.hidden_states[0]  = wte + wpe
#   out.hidden_states[i]  = input to block i   (i = 1..11 -> output of block i-1)
#   out.hidden_states[-1] = AFTER ln_f
# Record yours with a loop over me.transformer.h and find the first one that diverges.
