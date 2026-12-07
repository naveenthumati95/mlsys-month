"""
DataLoaderLite (Day 3): serves (B, T) next-token batches from tinyshakespeare, tokenized with GPT-2 BPE.

Sequential, not random: walk through the token stream in chunks of B*T, wrap around at the end.
(Week 1+ replaces the data source; the interface `next_batch() -> (x, y)` stays.)
"""
import tiktoken
import torch


class DataLoaderLite:
    def __init__(self, B: int, T: int, split: str = "train", path: str = "data/input.txt", val_frac: float = 0.1):
        """
        B, T:     batch size and sequence length
        split:    'train' (first 1 - val_frac of the tokens) or 'val' (last val_frac)
        path:     relative to the repo root, so run scripts from mlsys-month/

        TODO:
          1. read the file, encode with tiktoken.get_encoding("gpt2") -> torch.long tensor (~338k tokens)
          2. keep only this split's slice in self.tokens
          3. assert len(self.tokens) > B*T + 1 (otherwise a single batch doesn't fit)
          4. store B, T; self.reset()
          5. print once: split, number of tokens, batches per epoch (len // (B*T))
        """
        assert split in ("train", "val")
        self.B = B
        self.T = T
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        enc = tiktoken.get_encoding("gpt2")
        self.tokens = torch.tensor(enc.encode(text), dtype=torch.long)
        total_tokens = len(self.tokens)
        cut = int(total_tokens*(1-val_frac))
        if split == "train":
            self.tokens = self.tokens[:cut]
        else:
            self.tokens = self.tokens[cut:]
        num_tokens = len(self.tokens)
        assert num_tokens > B*T+1
        self.reset()
        print(f"split = {split}, no of tokens = {num_tokens}, batches per epoch = {num_tokens // (B*T)}")

    def reset(self) -> None:
        """Go back to the start of the split (call before every val evaluation so val loss is comparable)."""
        self.pos = 0

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns x, y: each (B, T) long tensors on CPU (the caller moves them to device).
        The trick (fine to copy):
            buf = self.tokens[self.pos : self.pos + B*T + 1]
            x = buf[:-1].view(B, T)    # inputs
            y = buf[1:].view(B, T)     # targets, shifted by one
        Then advance self.pos by B*T (not B*T + 1: why?).
        If the NEXT batch wouldn't fit (pos + B*T + 1 > len), reset to 0.
        """
        B = self.B
        T = self.T
        buf = self.tokens[self.pos : self.pos + B*T + 1]
        x = buf[:-1].view(B,T)
        y = buf[1:].view(B,T)
        self.pos += B*T
        if self.pos + B*T + 1 > len(self.tokens):
            self.reset()
        return x, y


if __name__ == "__main__":
    # ✅ smoke test: python -m mlsys.data   (from mlsys-month/)
    B, T = 4, 32
    dl = DataLoaderLite(B, T, "train")
    x, y = dl.next_batch()
    assert x.shape == y.shape == (B, T) and x.dtype == torch.long
    assert torch.equal(x.view(-1)[1:], y.view(-1)[:-1]), "y must be x shifted by one across the flat chunk"
    x2, _ = dl.next_batch()
    assert torch.equal(x2.view(-1)[0], y.view(-1)[-1]), "batches must be contiguous: next x starts where last y ended"
    for _ in range(len(dl.tokens) // (B * T) + 5):   # run past the end: must wrap, not crash
        dl.next_batch()
    dl.reset(); xr, _ = dl.next_batch(); assert torch.equal(xr, x), "reset() must restart at token 0"
    val = DataLoaderLite(B, T, "val")
    assert len(val.tokens) < len(dl.tokens)
    enc = tiktoken.get_encoding("gpt2")
    print("data OK. first batch row 0:", repr(enc.decode(x[0].tolist())))
