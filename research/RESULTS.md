# Measured results (2026-12-16)

Setup: byte-level GPT (4 layers, d=192, 4 heads, ctx 128), trained from scratch on
12 MB of Python standard-library source, **14 / 13 minutes wall-clock on 1 CPU core each**.
Hybrid = every attention/MLP linear is `W = B(theta) + U V^T + S` (K=4 cosine terms,
rank 16, 2 % sparse support). Single seed. These are tiny, short runs; treat as a smoke test.

| Model | Linear params stored | Linear storage ratio | Total stored params | Steps | Val loss (nats/byte) | Val bits/byte |
|-------|---------------------:|---------------------:|--------------------:|------:|---------------------:|--------------:|
| dense  | 1,769,472 | 1.00 | 1,846,656 | 1925 | **1.343** | **1.938** |
| hybrid |   267,640 | 0.15 |   344,824 | 1503 | 2.332 | 3.365 |

Findings
- The hybrid model is a working LLM (trains, generates) at ~15 % of the linear-layer parameters, but is
  clearly worse at equal wall-clock. Part of the gap is fewer steps (the hybrid layer rebuilds W each forward pass);
  part is capacity. This run does not separate the two.
- The equation-generated base `B` is the weakest ingredient; it was not ablated here (`--n_terms 0` does that).
- Post-hoc compression of the *trained dense* weights (`runs/analysis_dense.txt`) is poor:
  e.g. rank 64 + 10 % sparse still leaves ~25-30 % relative error at ~0.6 storage ratio.
  Trained weights are high-entropy, consistent with the cautions in `hybrid_representation.md`.
- `model.pt` size on disk for the hybrid model is larger than its "stored params" suggests (int64 indices, fp32).
  Storage ratio above is parameter-count based, not bytes.

Not done: Voltron-1.4-mini itself (no GPU; Hugging Face unreachable in the build sandbox), activation MSE,
downstream code pass-rate, ablations, multiple seeds.
