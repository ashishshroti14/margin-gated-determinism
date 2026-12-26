# Margin-Gated Batch-Invariant Decoding (MG-BID): The 1-ULP IEEE-754 Bifurcation Law, Hidden Prefill-vs-Decode Kernel Drift, and Zero-Kernel Batch Determinism

> [!IMPORTANT]
> **Executive Headline (5 Lossless FP16 Open LLMs · Stock PyTorch/SDPA Kernels):** Across **5 distinct architectures** (`DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen3-4B` Thinking, `SmolLM3-3B` Thinking, `Qwen3-4B-Instruct-2507`, `Llama-3.2-3B-Instruct`), **`97.0%–100.0%`** of all batch-size greedy divergences (`BS=1` vs `BS∈{4, 8, 16, 24}`) AND **`100.0%` (`28/28`)** of a newly isolated **`BS=1` Prefill-vs-Decode (`Q=S` vs `Q=1`) kernel drift** concentrate inside **`< 1.0%` (`0.08%–0.95%`)** of tokens whose top-2 logit margin is **`≤ 1 IEEE-754 FP16 ULP`**. Applying a single canonical unpadded `BS=1` full-prefix tie-breaker ONLY when top-2 margin `< 0.05` (**Live `MG-BID`**) lifts simultaneous 4-batch SHA-256 bit-exactness (`BS=1 == BS=4 == BS=8 == BS=24`) across 3 RLVR thinking families from **`72.2% → 98.6%` (`52/72 → 71/72`, exact McNemar $p = 3.81\times 10^{-6}$)** and eliminates **100.0% of answer flips (`72/72` identical answers, $p = 3.05\times 10^{-5}$)** at **`11.6×–16.4×` GPU speedup over `BS=1`** (`+8.7%–17.3%` overhead vs raw `BS=8`) — using **zero custom CUDA kernels** and **zero FP32 weight casting**.

---

## 1. Plain-English Motivation: Why Does Greedy Decoding (`temperature = 0`) Still Flip Answers?

When you set `temperature = 0` (greedy decoding), an LLM is supposed to be deterministic: the same prompt should always produce the exact same tokens and final answer. Yet in real serving stacks (vLLM, SGLang, Hugging Face `generate`), running a request alone (`BS=1`) versus inside a batch of `4`, `8`, or `24` concurrent users silently changes up to **`25.0%`** of final reasoning answers!

Why? Floating-point addition in FP16 is **not associative** (`(a + b) + c != a + (b + c)`). Changing batch size changes cuBLAS/SDPA matrix-multiply tiling and reduction order, nudging output logits by roughly **`10^-4` to `10^-2`**. Existing fixes — Thinking Machines' batch-invariant CUDA kernels (*30–74% throughput penalty*) or full-FP32 casting (*LayerCast*, 2× VRAM) — pay that compute tax on **100% of every generated token**.

We asked a sharper systems question: **How often can a tiny `~1-ULP` FP16 reduction wobble actually flip `argmax`?** Only when the #1 and #2 candidate tokens are virtually tied! If `99%+` of tokens have a wide logit gap (`median margin ≈ 5.0`), why pay a determinism tax on the `99%` of tokens that can never flip?

---

## 2. Three Core Frontier Findings

### Law 1 — The 1-ULP IEEE-754 Concentration Law (`100×` Sparsity)
Across all **5 lossless FP16 architectures**, measuring the exact top-2 logit margin $\Delta z_t = z_{(1)} - z_{(2)}$ and normalizing by the exact IEEE-754 FP16 Unit in the Last Place at $z_{(1)}$ ($\text{ULP}_{16}(z_{(1)})$):
- In **Study B** (`N = 72` RLVR `<think>` tasks across `BS ∈ {1, 4, 8, 24}`): **`32/33` (`97.0%`)** of all `BS=1` vs `BS∈{4,8,24}` divergence events occurred at **`≤ 1 FP16 ULP`** (`100.0%` on `DeepSeek-R1-1.5B` and `SmolLM3-3B`; `92.9%` on `Qwen3-4B`).
- In **Study A** (`N = 128` across `DeepSeek-R1-1.5B` 640-tok, `Qwen3-4B-Instruct-2507`, `Llama-3.2-3B-Instruct`): **`100.0%`** of `BS=16` divergences occurred at **`≤ 1 FP16 ULP`**, while only **`0.08%–0.95%`** of all trace tokens ever fell below $\epsilon = 0.05$.

![Figure 1: IEEE-754 1-ULP Concentration and Hidden BS=1 Prefill-vs-Decode Kernel Drift](figures/fig1_p12_ulp_cliff_and_prefill_drift.png)

### Law 2 — Hidden `BS=1` Prefill-vs-Decode (`Q=S` vs `Q=1`) Kernel Drift & Why KV-Sliced Re-Decode Fails
Our causal ablation uncovered a **second, previously unreported axis of FP16 nondeterminism** that persists even at **`BS=1` with zero batching**:
- A KV-cached incremental decode step (`use_cache=True`, query length `Q=1`, cuBLAS GEMV / SDPA `M=1`) has a different FP16 reduction order than an unpadded full-prefix forward pass (`use_cache=False`, query length `Q=S`, cuBLAS GEMM / SDPA `M=S`).
- Comparing `RAW_BS1 (Q=1)` directly against `MGBID_BS1 (Q=S tie-breaker)` at `BS=1`: traces diverge on **`37.5%`** (`DeepSeek-R1-1.5B`), **`50.0%`** (`Qwen3-4B` Think), and **`29.2%`** (`SmolLM3-3B` Think), flipping **`20.8%–25.0%`** of final answers — with **`28/28` (`100.0%`) occurring at `≤ 1 FP16 ULP`**!
- This explains our clean negative ablation in **Study A**: naive **`MGBID-Step`** (slicing the batched KV cache and re-running only the 1-token `BS=1` decode step) **fails catastrophically** (`BitExact` drops to **`3.1%`** on `DeepSeek-R1`, **`18.8%`** on `Llama-3.2`, **`72.9%`** on `Qwen3-4B-Instruct`) because `1-ULP` drift is already baked into the batched prefill/past KV tensors!

### Law 3 — Live `MG-BID` Collapses `BS ∈ {1, 4, 8, 24}` to `98.6%` SHA-256 Bit-Exactness & `0.0%` Answer Flips
Whenever an active item in any batch (`BS ∈ {1, 4, 8, 16, 24}`) encounters $\Delta z_t < \epsilon$ ($\epsilon = 0.05$, `< 1%` of tokens), **Live `MG-BID`** evaluates ONE canonical unpadded `BS=1` full-prefix forward pass (`input_ids = prompt + gen_toks`, `use_cache=False`) to break the tie deterministically, then resumes fast batched KV-cached decoding!

![Figure 2: 4x4 SHA-256 Bit-Exact Batch-Invariance Matrices Across 3 RLVR Thinking Families](figures/fig2_p12_4x4_invariance_heatmaps.png)

| RLVR Thinking Model (Lossless FP16, `N=24 × 4 BS`) | Raw All-4 Bit-Exact (95% CI) | **MG-BID All-4 Bit-Exact (95% CI)** | Raw Max Pair Flip → **MG-BID** | Gated Tok (`BS=8`) | `BS=8` OH / `BS=24` Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DeepSeek-R1-Distill-Qwen-1.5B` | `79.2%` `[59.5, 90.8]` | **`100.0%`** `[86.2, 100.0]` | `8.3%` → **`0.0%`** | `0.93%` | `+9.1%` / **`16.4×`** |
| `Qwen/Qwen3-4B` (Thinking) | `58.3%` `[38.8, 75.5]` | **`95.8%`** `[79.8, 99.3]` ($p=0.0039$) | `25.0%` → **`0.0%`** | `0.46%` | `+8.7%` / **`14.7×`** |
| `HuggingFaceTB/SmolLM3-3B` (Thinking) | `79.2%` `[59.5, 90.8]` | **`100.0%`** `[86.2, 100.0]` | `12.5%` → **`0.0%`** | `0.51%` | `+17.3%` / **`11.6×`** |
| **Pooled Study B (`N = 72`, `432` Pairs)** | **`72.2%`** `[61.0, 81.2]` | **`98.6%`** `[92.5, 99.8]` (**$p = 3.81\times 10^{-6}$**) | **`25.0%` → `0.0%`** (**$p = 3.05\times 10^{-5}$**) | **`0.63%`** | **`+8.7%–17.3%`** / **`11.6–16.4×`** |

In **Study A** (`N = 128` across `DeepSeek-R1-1.5B` 640-tok, `Qwen3-4B-Instruct-2507`, and `Llama-3.2-3B-Instruct`), `MG-BID-Pref (eps=0.05)` lifted `BS=8` vs `BS=16` exact trajectory agreement from **`85.2%` (`109/128`) → `100.0%` (`128/128`, exact McNemar $p = 3.81\times 10^{-6}$)** (`DeepSeek-R1-1.5B`: `65.6% → 100.0%`, $p=9.77\times 10^{-4}$; `Llama-3.2-3B`: `83.3% → 100.0%`, $p=7.81\times 10^{-3}$).

![Figure 3: Determinism-Throughput Pareto Frontier and Batched KV-Drift Ablation](figures/fig3_p12_throughput_pareto.png)

---

## 3. Honest Limitations & Boundary Conditions

1. **Single Residual Non-Exact Item (`1/72`, Qwen3-4B Item #5):** On 1 of 24 `Qwen3-4B` Thinking prompts (`BS=1/24` vs `BS=4/8`), a razor-edge token had batched margin slightly above `0.05` (`0.05 < Δz < 0.08`) in one batching configuration while crossing `argmax` in another — yet **final answers remained `100.0%` (`24/24`) identical (`0.0%` flips)**. Raising `ε` from `0.05 → 0.10` closes that tail at `~1.1%` gated tokens.
2. **Prefix Tie-Break Scaling on Very Long Contexts (`> 8K` tokens):** Because `MG-BID` invokes a full-prefix `BS=1` forward pass on `< 1%` of tokens, its wall-clock overhead scales linearly with sequence length (`+8.7%–17.3%` at `BS=8`, `+24.2%–35.7%` at `BS=24` on `~320`-token traces). At `> 16K` context lengths, caching a clean `BS=1` KV checkpoint every `K` steps or combining `MG-BID` with chunked deterministic prefill keeps overhead bounded.
3. **Truncation & Precision Scope:** Study B evaluated `max_new_tokens = 320` on `N=24` per thinking model to fit all 8 batch runs inside a single T4 session (where raw `DeepSeek-R1-1.5B` and `Qwen3-4B` thinking traces often truncate before `\boxed{}`, whereas Study A verified `100.0%` cross-batch invariance on non-truncated `95.8%–100.0%` accuracy Instruct CoT models and `640`-token DeepSeek-R1). All experiments ran in strict lossless FP16 SDPA on NVIDIA T4; BF16 Hopper/Blackwell replication (where ULP is `8×` coarser at `~0.125` around logit `16` -> expecting even larger raw divergence and higher `ε ≈ 0.25` optimal gate!) is a direct high-value follow-up.
