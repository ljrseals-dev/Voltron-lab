# Voltron-Equation-Lab

**Research laboratory connecting Voltron (LFM3) weights, equation-based weight discovery, Brute Genius combinatorial search, and practical LoRA/GGUF tuning.**

This repository is an **honest feasibility + runnable skeleton** project. It does **not** claim a working “perfect LLM master prompt” or continuous prompt-driven weight rewriting. Those ideas remain research goals.

## Mission

Explore whether compact mathematical representations (low-rank + sparse + equation-generated components) can usefully describe or compress the weights of small open models such as **Voltron-1.4-mini**, while providing practical tooling for iterative LoRA fine-tuning under a local handshake protocol.

## Related Projects (same author: ljrseals-dev)

| Project | Role | Status |
|---------|------|--------|
| [Weights-equation](https://github.com/ljrseals-dev/Weights-equation) | Research design for equation-based LLM weight discovery | Skeleton / blueprints |
| [redesigned-fiesta](https://github.com/ljrseals-dev/redesigned-fiesta) (Brute Genius) | Exhaustive discrete combinatorial search MCP server | Working (burns money fast) |
| [Project-Cortex](https://github.com/ljrseals-dev/Project-Cortex) / 5-Senses | Classical AI laboratory (Hopfield, expert system, n-gram) | Working – deliberately **not** an LLM wrapper |
| [Voltron-1.4-mini](https://huggingface.co/Akahsizrr/voltron-1.4-mini) + [GGUF](https://huggingface.co/Akahsizrr/voltron-1.4-mini-GGUF) | Target small hybrid model (LFM3 architecture) | Public weights |

## What This Repo Actually Provides

1. **Honest status document** (`research/STATUS.md`) – what is and is not feasible today.
2. **Local handshake protocol** (`configs/handshake.json`) for iterative LoRA rounds.
3. **Runnable Unsloth LoRA tuning loop** (`scripts/tune_loop.py`) that reads/writes the handshake file.
4. **Research notes** on hybrid weight representations:
   \[
   W_l = B_l + U_l V_l^T + S_l
   \]
   (equation-generated base + low-rank correction + sparse residual).
5. **Planned experiment checklist** for measuring low-rank + sparse compressibility of Voltron weights.
6. Pointers to real tools for weight inspection/editing (LARQL, RuVLLM, BrainSurgery, etc.).

## Runnable LLM (new)

A small byte-level GPT lives in `src/voltron_lab/` and runs anywhere with PyTorch (CPU is fine). Its linear layers can be
dense or the repo's hybrid form `W = B(theta) + U V^T + S`.

```bash
pip install torch
export PYTHONPATH=src
python -m voltron_lab.train --linear dense  --minutes 14 --out runs/dense     # baseline
python -m voltron_lab.train --linear hybrid --minutes 14 --out runs/hybrid    # B + UV^T + S
python -m voltron_lab.generate runs/dense "def fibonacci(n):"                 # use the model
python -m voltron_lab.analyze runs/dense/model.pt                             # low-rank + sparse table
python -m pytest tests
```

Trained checkpoints are included in `runs/`. Measured numbers (and caveats) are in `research/RESULTS.md`:
the hybrid model works at ~15 % of the linear-layer parameters but is much worse than dense at equal compute.
This is a from-scratch toy model, **not** Voltron-1.4-mini; `scripts/tune_loop.py` is still the skeleton for real Voltron LoRA rounds.

## Quick Start (Practical Path)

```bash
# 1. Install dependencies (CUDA/ROCm required for Unsloth GGUF training)
pip install unsloth "gguf>=0.17.0" trl datasets

# 2. Place or download a Voltron GGUF (example)
# huggingface-cli download Akahsizrr/voltron-1.4-mini-GGUF --local-dir ./models

# 3. Edit configs/handshake.json with your paths and acceptance gate

# 4. Run one or more rounds
python scripts/tune_loop.py
```

The loop:
- Loads the current handshake configuration
- Attaches LoRA to the base model / GGUF
- Trains for the configured epochs
- Exports a LoRA GGUF adapter
- Updates the handshake with metrics and acceptance decision
- Adjusts learning rate / rank on rejection

This is **standard parameter-efficient fine-tuning**, not prompt-driven weight surgery.

## Why the Original “Master Prompt + Continuous GGUF Tuning” Vision Is Not Viable Yet

| Expectation | Reality | Breakpoint |
|-------------|---------|------------|
| Master prompt drives weight updates | No public interface exists for prompt → weight rewrite | Training loops are required |
| Brute Genius searches continuous weights | Brute Genius only enumerates discrete Cartesian products | Continuous tensors are not discrete combinations |
| Weights-equation reads + reconstructs | Currently a design skeleton; no full runtime reconstruction | Importer + evaluation still needed |
| Project-Cortex participates | Classical AI system (Hopfield / expert / n-gram); no Safetensors/GGUF path | Different architecture |

Brute Genius remains useful for **discrete hyper-parameter search** (rank, alpha, learning-rate grid, target modules) once an objective function and cost ceiling are defined.

## Directory Layout

```
Voltron-Equation-Lab/
├── README.md
├── LICENSE
├── configs/
│   └── handshake.json          # Local protocol state
├── scripts/
│   └── tune_loop.py            # Unsloth LoRA + handshake
├── research/
│   ├── STATUS.md               # Honest feasibility
│   ├── hybrid_representation.md
│   └── experiment_plan.md
├── src/                        # Future importer / evaluation code
└── docs/
    └── references.md
```

## Next Concrete Steps

1. Obtain Voltron-1.4-mini (and 1.5 when released) weights.
2. Implement a GGUF / Safetensors importer (see Weights-equation blueprints).
3. Measure reconstruction error and storage ratio under low-rank + sparse decompositions.
4. Define a discrete search space and objective, then call `brute_genius_plan` before any expensive run.
5. Keep the classical components of Project-Cortex completely separate unless an explicit classical↔LLM bridge is designed.

## License

MIT. See `LICENSE`.

This is a research and tooling repository. No claim is made that any model has been reconstructed from equations until inference succeeds on real weights with measured metrics.

---

**Author context:** ljrseals-dev  
**Related X discussion:** see public posts by @RoliumGens regarding Voltron n-gram work (verify independently).
