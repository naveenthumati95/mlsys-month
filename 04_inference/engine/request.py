"""One request and its progress. Everything the scheduler needs to know about a request is here."""
from dataclasses import dataclass, field


@dataclass(eq=False)  # requests are compared by identity
class Request:
    """
    tokens   = prompt + out: all tokens known so far.
    n_cached = how many of them have their K and V in the pool. The rest still has to go through the model:
               the whole prompt before prefill, exactly one token (the newest) while decoding.
    """
    id: int
    prompt: list[int]
    max_new: int
    out: list[int] = field(default_factory=list)
    n_cached: int = 0
    n_preempted: int = 0

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.out

    @property
    def n_tokens(self) -> int:
        return len(self.prompt) + len(self.out)

    @property
    def n_pending(self) -> int:
        """Tokens that still have to go through the model before the next one can be sampled."""
        return self.n_tokens - self.n_cached

    @property
    def finished(self) -> bool:
        return len(self.out) >= self.max_new
