# 04_inference: serving GPT-2 efficiently

Prefill and decode, the KV cache, batching, paged KV memory, and a study of chunked prefill on a T4.

## Files
| file | what it is |
|---|---|
| `kvcache.py` | `KVCache` (one fixed allocation for all layers) and greedy `generate` |
| `../mlsys/gpt.py` | `model(idx, cache=cache)`: runs only the new tokens |
| `decode_bench.py` | prefill time vs prompt length, decode ms/step and tok/s vs batch size, cached vs uncached generation |
| `engine/` | the serving engine: `request.py`, `block_manager.py` (block tables), `paged_kv.py` (the KV pool), `scheduler.py` (continuous batching), `engine.py` (the loop and the mixed prefill + decode forward pass) |
| `engine_demo.py` | the same requests one by one and through the engine: tok/s, iterations, KV memory used |
| `notes.md` | predictions, results, questions and answers |
| `colab.ipynb` | the T4 runs |

## Run
```bash
pytest -q tests/test_kvcache.py                                      # CPU, a few seconds
pytest -q tests/test_blocks.py tests/test_scheduler.py tests/test_engine.py
python 04_inference/kvcache.py                                       # tiny model, cached == uncached
python 04_inference/decode_bench.py --device cpu --model tiny        # dry run of the benchmark
python 04_inference/decode_bench.py                                  # T4: writes results/{prefill,decode,generate}.csv
python 04_inference/engine_demo.py                                   # T4: writes results/engine.csv
```

## Results

### KV cache (Day 1)
| | value |
|---|---|
| KV cache size, GPT-2 small, fp16 | 36 KiB per token, 36.0 MiB per 1,024-token request (15% of the weight bytes) |
| Tokens through the model for 200 new tokens after a 64-token prompt | 263 with the cache, 32,700 without |
| Cached vs uncached logits, prompt cut into pieces of any size | max abs diff < 1e-5 (CPU, fp32) |

### Prefill and decode on the T4 (Day 2)
Eager PyTorch, fp16, SDPA, random weights, Colab T4, Dec 30, one session. Decode starts from a 200-token cache. `launch` is the time until the Python call returns, `step` until the GPU is done. `mbu` = (weights + cache read) ÷ 259 GB/s ÷ step.

| decode | B | launch ms | step ms | tok/s | mbu |
|---|---|---|---|---|---|
| GPT-2 small (124M) | 1 | 5.01 | 5.31 | 188 | 19% |
| | 8 | 5.27 | 5.69 | 1,406 | 22% |
| | 16 | 5.34 | 5.80 | 2,758 | 26% |
| | 32 | 5.38 | 6.01 | 5,329 | 34% |
| GPT-2 large (774M) | 1 | 14.98 | 15.49 | 65 | 40% |
| | 8 | 15.43 | 16.14 | 496 | 45% |
| | 16 | 15.51 | 16.37 | 977 | 53% |
| | 32 | 20.76 | 21.97 | 1,457 | 52% |

| prefill, step ms | T = 256 | 512 | 768 | 960 |
|---|---|---|---|---|
| GPT-2 small | 7.0 | 8.8 | 11.5 | 15.2 |
| GPT-2 large | 24.5 | 46.8 | 75.0 | 91.9 |

- **Eager decode is overhead-bound, not bandwidth-bound:** launching the kernels takes 90–97% of every decode step, for both models. Bandwidth alone would allow about 1,000 tok/s for GPT-2 small at batch 1, against 188 measured.
- **Batching is almost free here:** 32× the requests cost GPT-2 small 13% more time per step.
- **The KV cache hardly shows in the wall time of a short generation:** 200 tokens after a 64-token prompt take 1,046 ms with the cache and 1,101 ms without (GPT-2 small), although the cache cuts the tokens through the model by 124×. Both versions launch about the same number of kernels, and that is what takes the time. GPT-2 large gains more (3,477 vs 4,262 ms, 1.23×).
- Launch times are noisy on Colab: the T = 64 and 128 prefill rows of GPT-2 small (8–12 ms) are slower than T = 256, so they are left out of the table.

### Continuous batching and paged KV on the T4 (Day 2)
*(not measured yet)*

## Gotchas
- **The causal mask on top of a non-empty cache is not square.** With T new tokens and S tokens in total it is (T, S), shifted right by the S − T cached ones. `is_causal=True` in `scaled_dot_product_attention` aligns the triangle to column 0 instead, which hides cached tokens. One-token steps need no mask.
- **Every layer writes at the same position**, so the cache length moves once per forward pass, after the last layer, not inside `update`.
- **Compare tokens in fp32 on the CPU.** In fp16 a different batch shape can flip a near-tie between two tokens, and the texts diverge from there.
