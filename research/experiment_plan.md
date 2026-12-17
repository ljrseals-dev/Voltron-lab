# Experiment Plan

## Phase 0 – Environment & Data

- [ ] Download Voltron-1.4-mini (Safetensors) and at least one GGUF quantization.
- [ ] Confirm Unsloth + transformers versions that support GGUF training on the available accelerator.
- [ ] Prepare a small evaluation JSONL (code / math / instruction samples) with a `"text"` field.

## Phase 1 – Baseline LoRA Handshake

- [ ] Fill `configs/handshake.json` with real paths and a computable acceptance metric.
- [ ] Run 2–3 rounds of `scripts/tune_loop.py`.
- [ ] Verify adapter export and that rejected rounds correctly adjust hyperparameters.

## Phase 2 – Compressibility Measurement

- [ ] Implement (or import) a tensor-level low-rank + sparse analyzer.
- [ ] Produce a table: layer name, original size, rank-k size, residual sparsity, reconstruction MSE.
- [ ] Decide whether the residual is small enough to motivate equation search.

## Phase 3 – Discrete Search with Brute Genius

- [ ] Define a discrete Cartesian product over LoRA rank, alpha, learning-rate bins, and target-module subsets.
- [ ] Write a callable objective that runs a short training + evaluation pass.
- [ ] Call `brute_genius_plan` first and respect the returned cost ceiling.
- [ ] Launch only after the plan is accepted.

## Phase 4 – Documentation & Honesty

- [ ] Record all storage ratios, errors, and downstream metrics.
- [ ] Update `research/STATUS.md` with measured numbers.
- [ ] Never claim reconstruction until inference on the reconstructed weights succeeds.

## Out of Scope (for now)

- Continuous weight optimization inside Brute Genius.
- Treating Project-Cortex as a weight importer or equation engine.
- Prompt-only weight surgery.
