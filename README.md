# Margin-Gated Batch-Invariant Decoding (MG-BID): The 1-ULP IEEE-754 Bifurcation Law, Hidden Prefill-vs-Decode Kernel Drift & Zero-Kernel Batch Determinism

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Dataset on HF](https://img.shields.io/badge/HF%20Dataset-margin--gated--determinism--bench-yellow)](https://huggingface.co/datasets/ashishshroti14/margin-gated-determinism-bench)
[![Research Note](https://img.shields.io/badge/Research%20Note-14-1F6F8B)](https://ashishshroti14.github.io/notes/margin-gated-determinism)

Auditing lossless FP16 greedy decoding across **5 distinct open LLM architectures** (`DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen3-4B` Thinking, `SmolLM3-3B` Thinking, `Qwen3-4B-Instruct-2507`, `Llama-3.2-3B-Instruct`) using **100% stock PyTorch/SDPA kernels** reveals three inference-systems laws:

1. **The 1-ULP IEEE-754 Bifurcation Law (`100×` Sparsity):** **`97.0%–100.0%`** of all batch-size greedy divergences (`BS=1` vs `BS∈{4, 8, 16, 24}`) concentrate inside **`< 1.0%` (`0.08%–0.95%`)** of tokens whose top-2 logit margin is **`≤ 1 IEEE-754 FP16 ULP`**.
2. **Hidden `BS=1` Prefill-vs-Decode Kernel Drift (`Q=S` vs `Q=1`):** Even at `BS=1` with zero batching, incremental KV-cached decode (`Q=1`) and full-prefix forward (`Q=S`) diverge on **`29.2%–50.0%`** of RLVR `<think>` traces (**`20.8%–25.0%`** answer flips, **`100.0%` at `≤ 1 ULP`**) — explaining why naive KV-sliced 1-token tie-breaking (`MGBID-Step`) fails catastrophically (`3.1%–72.9%` bit-exactness).
3. **Zero-Kernel Batch-Invariant Decoding (`MG-BID`):** Triggering ONE canonical unpadded `BS=1` full-prefix tie-breaker ONLY when top-2 logit margin `< 0.05` (`0.46%–0.93%` of tokens) lifts simultaneous 4-batch SHA-256 bit-exactness (`BS=1 == BS=4 == BS=8 == BS=24`) across 3 RLVR thinking families from **`72.2% → 98.6%` (`52/72 → 71/72`, exact McNemar $p = 3.81\times 10^{-6}$)** and eliminates **`100.0%` of answer flips (`72/72` identical answers, $p = 3.05\times 10^{-5}$)** at **`11.6×–16.4×` GPU speedup over `BS=1`** (`+8.7%–17.3%` overhead vs raw `BS=8`) — with **zero custom CUDA kernels** and **zero FP32 weight casting**.

![IEEE-754 1-ULP Concentration and Hidden BS=1 Prefill-vs-Decode Kernel Drift](figures/fig1_p12_ulp_cliff_and_prefill_drift.png)
![4x4 SHA-256 Bit-Exact Batch-Invariance Matrices Across 3 RLVR Thinking Families](figures/fig2_p12_4x4_invariance_heatmaps.png)
![Determinism-Throughput Pareto Frontier and Batched KV-Drift Ablation](figures/fig3_p12_throughput_pareto.png)

## Quickstart

```bash
pip install -r requirements.txt
python scripts/analyze_and_plot_p12.py
```

Full statistical tests, ablation audits, and boundary conditions are in [REPORT.md](REPORT.md).

## Citation

```bibtex
@misc{shroti2026margingateddeterminism,
  author       = {Ashish Kumar Shroti},
  title        = {Margin-Gated Batch-Invariant Decoding (MG-BID): The 1-ULP IEEE-754 Bifurcation Law, Hidden Prefill-vs-Decode Kernel Drift, and Zero-Kernel Batch Determinism},
  year         = {2026},
  howpublished = {\url{https://github.com/ashishshroti14/margin-gated-determinism}}
}
```
