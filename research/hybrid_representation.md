# Hybrid Weight Representation

Taken from the design notes in `ljrseals-dev/Weights-equation`.

## Core Form Under Investigation

\[
W_l = B_l + U_l V_l^T + S_l
\]

or the more general parameterized version

\[
W_l = G_l(\theta, z) + U_l V_l^T + Q_l(R_l)
\]

Where:

- \(B_l\) / \(G_l(\theta, z)\) – equation-generated or structured base component (experimental)
- \(U_l V_l^T\) – low-rank correction (strong empirical precedent)
- \(S_l\) / \(Q_l(R_l)\) – sparse or quantized residual

## Empirical Reality Check

- Low-rank + sparse decompositions have supporting literature and practical toolkits.
- Pure polynomial / trigonometric / Fourier generation of high-entropy Transformer weights has no strong supporting precedent and is treated as an ablation baseline expected to under-perform.
- Any claim of full reconstruction must be accompanied by:
  - storage ratio (bytes of representation vs original)
  - weight reconstruction MSE / max absolute error
  - activation MSE on representative inputs
  - downstream metrics (perplexity, code pass rates, etc.)

## Relation to Voltron

Voltron-1.4-mini is a hybrid architecture (gated short convolutions + sliding-window + global attention) on an LFM3 backbone. The same hybrid representation can be applied layer-wise, but the short-convolution parameters may require different treatment than pure attention projections.

## Next Measurement Tasks

1. Load a Voltron Safetensors or GGUF checkpoint.
2. For each linear / projection tensor, compute:
   - rank-k approximation error for k = 4, 8, 16, 32, 64
   - sparse residual after low-rank subtraction
3. Record total storage under various quantization schemes of the factors.
4. Decide whether the residual is small enough to justify further equation search on the residual only.
