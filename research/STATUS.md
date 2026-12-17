# Honest Status – Voltron-Equation-Lab

Last updated: 2026-12-16

## Summary

The pipeline originally envisioned (“Brute Genius searches equations → Weights-equation reconstructs Transformer layers → perfect master prompt drives continuous GGUF tuning of Voltron”) does **not** exist as a working system.

What exists today:

| Component | Reality |
|-----------|---------|
| Brute Genius (`redesigned-fiesta`) | Working exhaustive discrete Cartesian-product search MCP server. Warns that it “burns money very fast”. Requires `brute_genius_plan` first. |
| Weights-equation | Research design / blueprints for equation-based weight discovery. Hybrid form \(W_l = B_l + U_l V_l^T + S_l\). No full runtime reconstruction of a production LLM. |
| Project-Cortex / 5-Senses | Classical AI laboratory (Hopfield, expert system, n-gram, BM25). Explicitly **not** an LLM wrapper. No weight importer. |
| Voltron-1.4-mini | Public LFM3-based ~1.7B model + GGUF quantizations. Stronger code/math relative to base. Separate n-gram research claims by the model author exist but are independent of this lab. |
| Practical path in this repo | Unsloth LoRA + local JSON handshake protocol. Standard PEFT, not equation-driven surgery. |

## Update 2026-12-16

A runnable small LLM with hybrid `B + UV^T + S` layers, a tensor-level low-rank + sparse analyzer, and tests now exist
(`src/voltron_lab/`). Measured results: `research/RESULTS.md`. Still not done: anything on real Voltron weights.

## Feasible Near-Term Work

1. **Low-rank + sparse analysis** of Voltron tensors (storage ratio, reconstruction MSE, activation MSE).
2. **Discrete hyper-parameter search** with Brute Genius over LoRA rank / alpha / learning-rate grids once an objective function is defined.
3. **Iterative LoRA fine-tuning** under the handshake protocol supplied in `configs/handshake.json`.
4. **Importer skeleton** for GGUF / Safetensors (align with Weights-equation plans).

## Not Feasible (Yet)

- Prompt text that directly rewrites floating-point weight tensors.
- Continuous weight search inside Brute Genius (it only handles discrete spaces).
- Claiming a “perfect LLM build master prompt” that produces a production model from equations alone.
- Treating Project-Cortex as a weight-equation engine.

## Recommended Discipline

- Always call cost-planning tools before any Brute Genius launch.
- Record storage ratios and reconstruction error honestly.
- Keep classical components of Project-Cortex separate until an explicit bridge is designed and tested.
- Prefer reversible overlays / LoRA adapters over destructive base-model edits.
