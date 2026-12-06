"""
Day 2: sample from pretrained GPT-2 124M with top-k sampling.

Run:  python 00_bridge/sample_gpt2.py
Expect 5 different, English-looking continuations of the prompt.
"""
import tiktoken
import torch
from torch.nn import functional as F

from mlsys.gpt import GPT

PROMPT = "Hello, I'm a language model,"
NUM_SAMPLES = 5
MAX_LENGTH = 30   # total tokens including the prompt
TOP_K = 50
SEED = 42


@torch.no_grad()
def sample(model: GPT, idx: torch.Tensor, max_length: int, top_k: int, generator: torch.Generator) -> torch.Tensor:
    """
    idx: (B, T0) prompt tokens -> returns (B, max_length)
    Each step:
      1. logits = model(idx)[0][:, -1, :]                  -> (B, V)
      2. probs = softmax(logits)
      3. topk_probs, topk_idx = torch.topk(probs, top_k)   -> each (B, top_k)
      4. pick = torch.multinomial(topk_probs, 1, generator=generator)  -> (B, 1), index INTO the top-k
      5. next_tok = torch.gather(topk_idx, -1, pick)       -> (B, 1), real token id
      6. append to idx
    (multinomial renormalizes, so no need to divide topk_probs by their sum.)
    """
    # TODO
    B, T0 = idx.shape
    for _ in range(max_length-T0):
        logits = model(idx)[0][:,-1,:] # (B,V)
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_idx = torch.topk(probs, top_k) # each (B,top_k)
        pick = torch.multinomial(topk_probs,1,generator=generator)
        next_tok = torch.gather(topk_idx, -1, pick) # (B,1)
        idx = torch.cat([idx, next_tok], dim=-1)
    return idx

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", device)

    # TODO: model = GPT.from_pretrained("gpt2"), .eval(), .to(device)
    model = GPT.from_pretrained("gpt2")
    model.eval()
    model = model.to(device)
    # TODO: enc = tiktoken.get_encoding("gpt2"); tokens = enc.encode(PROMPT)
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(PROMPT)
    # TODO: idx = tensor of shape (NUM_SAMPLES, len(tokens)) on device (repeat the prompt per row)
    idx = torch.tensor([tokens for _ in range(NUM_SAMPLES)], device=device, dtype=torch.long)
    # TODO: g = torch.Generator(device=device).manual_seed(SEED)
    #       (if MPS complains about generator device, sample on CPU or make the generator on 'cpu')
    g = torch.Generator(device=device).manual_seed(SEED)
    # TODO: out = sample(...); print each row decoded, prefixed with '>'
    out = sample(model, idx, MAX_LENGTH, TOP_K, g)
    for row in out:
        print(">", enc.decode(row.tolist()))

if __name__ == "__main__":
    main()
