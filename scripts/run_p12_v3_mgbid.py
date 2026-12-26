"""
Project #12 v3 Master Causal Experiment (`margin-gated-determinism`):
IEEE-754 FP16 ULP Tie Characterization & Live Margin-Gated Batch-Invariant Decoding (MG-BID)
across 3 distinct open-LLM architectures:
  1. deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (RLVR <think> reasoning, N=32, max_new=640)
  2. Qwen/Qwen3-4B-Instruct-2507              (Dense 4B step-by-step CoT, N=48, max_new=280)
  3. unsloth/Llama-3.2-3B-Instruct            (Llama-3.2 GQA 3B CoT, N=48, max_new=280)

Key guarantees (v3 hardened):
  - Canonical tokenization: chat prompt IDs built ONCE via apply_chat_template(..., tokenize=True)
    and manually left-padded for BS=8 / BS=16 so BS=1 and unpadded prefix IDs are 100% tensor-identical.
  - Mandatory Startup Bit-Exactness Assertion: verifies MGBID-Pref(eps=999.0) at BS=8 matches
    REF_BS1 100.0% token-for-token before starting any benchmark evaluation!
  - Exact FP16 ULP logging: records (top1_logit, margin) at every REF_BS1 step to compute exact
    IEEE-754 FP16 ULP distance (`margin / ulp(fp16(top1_logit))`) at every divergence event.
  - Level-1 vs Level-2 Causal Isolation:
      * MGBID-Step (eps=0.10): strips left-padding from sliced KV cache + runs 1-token BS=1 decode
        with exact cache_position -> isolates decode-step GEMM non-associativity vs. batched KV drift!
      * MGBID-Pref (eps=0.02, 0.05, [0.15 if <100%], plus BS=16 eps=0.05): exact unpadded BS=1
        prefix tie-break ONLY when top-2 logit margin < eps -> restores near-100% bit-exactness
        while preserving batched throughput!
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

BENCH_PATH = Path("/content/benchmark_p12_v2.json")
OUT_DIR = Path("/content/p12_v3_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    # (tag, repo, n_items, max_new_tokens, style)
    ("deepseek_r1_1.5b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 32, 640, "think_concise"),
    ("qwen3_4b_inst", "Qwen/Qwen3-4B-Instruct-2507", 48, 280, "cot_verify"),
    ("llama32_3b", "unsloth/Llama-3.2-3B-Instruct", 48, 280, "cot_verify"),
]

BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
INT_RE = re.compile(r"-?\d+")


def extract_answer(text: str) -> Optional[str]:
    ms = BOXED_RE.findall(text)
    if ms:
        nums = INT_RE.findall(ms[-1].replace(",", ""))
        if nums:
            return nums[-1]
    tail = text.split("</think>")[-1]
    nums = INT_RE.findall(tail.replace(",", ""))
    return nums[-1] if nums else None


def format_prompt_text(raw_prompt: str, style: str) -> str:
    if style == "cot_verify":
        return raw_prompt.replace(
            "Be concise and put your final integer inside \\boxed{}.",
            "Show every intermediate arithmetic step clearly on its own line, briefly double-check your final calculation once, and put your final integer inside \\boxed{}.",
        )
    return raw_prompt


def build_canonical_prompt_ids(tokenizer, items: List[dict], style: str) -> List[List[int]]:
    """Build exact canonical chat prompt token IDs ONCE so BS=1, BS=8, BS=16, and MGBID-Pref agree bit-for-bit."""
    all_ids: List[List[int]] = []
    for it in items:
        q = format_prompt_text(it["prompt"], style)
        msgs = [{"role": "user", "content": q}]
        try:
            enc = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=(style == "think_concise")
            )
        except TypeError:
            enc = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if hasattr(enc, "input_ids"):
            ids = enc["input_ids"]
        elif isinstance(enc, dict):
            ids = enc["input_ids"]
        else:
            ids = enc
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        all_ids.append([int(x) for x in ids])
    return all_ids


def left_pad_batch(batch_ids: List[List[int]], pad_id: int, device) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Manually left-pad canonical IDs -> guarantees BS=1 has pad_len=0 and tensor-identical input_ids."""
    max_len = max(len(x) for x in batch_ids)
    B = len(batch_ids)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    pad_lens: List[int] = []
    for i, seq in enumerate(batch_ids):
        p = max_len - len(seq)
        pad_lens.append(p)
        input_ids[i, p:] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[i, p:] = 1
    return input_ids, attn_mask, pad_lens


def slice_unpadded_kv_prev(pkv: DynamicCache, b_idx: int, pad_len: int) -> Tuple[DynamicCache, int]:
    """
    Extracts [1, H, L_prev, D] KV cache for item b_idx with:
      - leading left-pad positions [0:pad_len] stripped
      - final position [-1] stripped (so caller can re-run prev_tok at exact unpadded position L_prev!)
    Returns (new_cache, L_prev).
    """
    new_c = DynamicCache()
    seq_len = 0
    if hasattr(pkv, "layers"):
        for l_idx, lyr in enumerate(pkv.layers):
            k = lyr.keys[b_idx : b_idx + 1, :, pad_len:-1, :].contiguous()
            v = lyr.values[b_idx : b_idx + 1, :, pad_len:-1, :].contiguous()
            new_c.update(k, v, l_idx)
            if l_idx == 0:
                seq_len = int(k.shape[2])
    else:
        for l_idx in range(len(pkv.key_cache)):
            k = pkv.key_cache[l_idx][b_idx : b_idx + 1, :, pad_len:-1, :].contiguous()
            v = pkv.value_cache[l_idx][b_idx : b_idx + 1, :, pad_len:-1, :].contiguous()
            new_c.update(k, v, l_idx)
            if l_idx == 0:
                seq_len = int(k.shape[2])
    return new_c, seq_len


@torch.no_grad()
def forward_step(model, **kwargs):
    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)


@torch.no_grad()
def custom_greedy_decode(
    model,
    tokenizer,
    prompt_ids_list: List[List[int]],
    batch_size: int,
    max_new_tokens: int = 320,
    record_margins: bool = False,
    mgbid_mode: Optional[str] = None,  # None | "step" | "prefix"
    eps: float = 0.05,
) -> Dict:
    t0 = time.time()
    eos_id = tokenizer.eos_token_id
    eos_ids = set(eos_id) if isinstance(eos_id, (list, tuple, set)) else {int(eos_id)}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else int(next(iter(eos_ids)))
    out_list = [None] * len(prompt_ids_list)

    total_active_steps = 0
    total_gated_steps = 0
    total_token_flips_corrected = 0

    for b0 in range(0, len(prompt_ids_list), batch_size):
        b_seqs = prompt_ids_list[b0 : b0 + batch_size]
        B = len(b_seqs)
        input_ids, attn_mask, pad_lens = left_pad_batch(b_seqs, pad_id, model.device)

        # Prefill pass
        out = forward_step(model, input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
        pkv = out.past_key_values
        logits = out.logits[:, -1, :].float()  # [B, V]

        gen_toks = [[] for _ in range(B)]
        margins = [[] for _ in range(B)]
        top1_logits = [[] for _ in range(B)]
        finished = [False] * B

        for step in range(max_new_tokens):
            top2 = torch.topk(logits, k=2, dim=-1)
            next_ids = top2.indices[:, 0].clone()
            step_top1 = top2.values[:, 0].cpu().numpy()
            step_margins = (top2.values[:, 0] - top2.values[:, 1]).cpu().numpy()

            # Apply live MG-BID ONLY on active items whose top-2 margin < eps
            for bi in range(B):
                if finished[bi]:
                    continue
                total_active_steps += 1
                dm = float(step_margins[bi])
                if record_margins:
                    margins[bi].append(round(dm, 5))
                    top1_logits[bi].append(round(float(step_top1[bi]), 4))

                if mgbid_mode is not None and dm < eps:
                    total_gated_steps += 1
                    old_tok = int(next_ids[bi].item())
                    if mgbid_mode == "prefix":
                        seq_1 = torch.tensor([b_seqs[bi] + gen_toks[bi]], device=model.device, dtype=torch.long)
                        am_1 = torch.ones_like(seq_1)
                        o1 = forward_step(model, input_ids=seq_1, attention_mask=am_1, use_cache=False)
                        new_tok = int(torch.argmax(o1.logits[0, -1, :].float()).item())
                    elif mgbid_mode == "step":
                        if step == 0:
                            seq_1 = torch.tensor([b_seqs[bi]], device=model.device, dtype=torch.long)
                            am_1 = torch.ones_like(seq_1)
                            o1 = forward_step(model, input_ids=seq_1, attention_mask=am_1, use_cache=False)
                            new_tok = int(torch.argmax(o1.logits[0, -1, :].float()).item())
                        else:
                            pkv_1, l_prev = slice_unpadded_kv_prev(pkv, bi, pad_lens[bi])
                            prev_t = torch.tensor([[gen_toks[bi][-1]]], device=model.device, dtype=torch.long)
                            am_1 = torch.ones((1, l_prev + 1), device=model.device, dtype=torch.long)
                            cpos = torch.tensor([l_prev], device=model.device, dtype=torch.long)
                            o1 = forward_step(
                                model,
                                input_ids=prev_t,
                                attention_mask=am_1,
                                past_key_values=pkv_1,
                                cache_position=cpos,
                                use_cache=False,
                            )
                            new_tok = int(torch.argmax(o1.logits[0, -1, :].float()).item())
                            del pkv_1
                    else:
                        new_tok = old_tok

                    if new_tok != old_tok:
                        total_token_flips_corrected += 1
                        next_ids[bi] = new_tok

            all_done = True
            for bi in range(B):
                if not finished[bi]:
                    tok = int(next_ids[bi].item())
                    gen_toks[bi].append(tok)
                    if tok in eos_ids:
                        finished[bi] = True
                    else:
                        all_done = False
                else:
                    next_ids[bi] = pad_id

            if all_done or step == max_new_tokens - 1:
                break

            attn_mask = torch.cat([attn_mask, torch.ones((B, 1), device=model.device, dtype=attn_mask.dtype)], dim=1)
            out = forward_step(
                model,
                input_ids=next_ids.unsqueeze(1),
                attention_mask=attn_mask,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = out.past_key_values
            logits = out.logits[:, -1, :].float()

        for bi in range(B):
            txt = tokenizer.decode(gen_toks[bi], skip_special_tokens=True)
            out_list[b0 + bi] = {
                "tok_ids": gen_toks[bi],
                "margins": margins[bi] if record_margins else [],
                "top1_logits": top1_logits[bi] if record_margins else [],
                "ans": extract_answer(txt),
                "text_tail": txt[-140:],
            }
        del pkv
        torch.cuda.empty_cache()

    wall_s = time.time() - t0
    return {
        "outputs": out_list,
        "wall_s": round(wall_s, 2),
        "active_steps": total_active_steps,
        "gated_steps": total_gated_steps,
        "gated_pct": round(100.0 * total_gated_steps / max(1, total_active_steps), 3),
        "token_flips_corrected": total_token_flips_corrected,
    }


def run_startup_sanity_check(model, tokenizer, prompt_ids: List[List[int]], tag: str):
    """
    MANDATORY SELF-TEST before running benchmark:
    Verifies MGBID-Pref(eps=999.0) at BS=8 matches REF_BS1 100.0% bit-for-bit on first 2 prompts (32 tokens),
    and verifies MGBID-Step runs cleanly without cache/shape errors!
    """
    ref = custom_greedy_decode(model, tokenizer, prompt_ids[:2], batch_size=1, max_new_tokens=32, mgbid_mode=None)
    pref = custom_greedy_decode(model, tokenizer, prompt_ids[:8], batch_size=8, max_new_tokens=32, mgbid_mode="prefix", eps=999.0)
    for i in range(2):
        r_ids = ref["outputs"][i]["tok_ids"]
        p_ids = pref["outputs"][i]["tok_ids"]
        if r_ids != p_ids:
            raise AssertionError(
                f"SANITY CHECK FAILED for {tag} prompt {i}: MGBID-Pref(eps=999) != REF_BS1!\n"
                f"  REF : {r_ids[:12]}\n  PREF: {p_ids[:12]}"
            )
    # Also verify MGBID-Step runs cleanly with zero errors
    step_test = custom_greedy_decode(model, tokenizer, prompt_ids[:8], batch_size=8, max_new_tokens=16, mgbid_mode="step", eps=999.0)
    step_match = sum(1 for i in range(2) if step_test["outputs"][i]["tok_ids"] == ref["outputs"][i]["tok_ids"][:16])
    print(f"  [SANITY PASS] {tag}: MGBID-Pref(eps=999) == REF_BS1 100.0% bit-exact (2/2 x 32 tok); MGBID-Step OK ({step_match}/2 exact at 16 tok)", flush=True)


def evaluate_against_ref(items: List[dict], ref_run: Dict, pert_run: Dict, label: str) -> Dict:
    ref = ref_run["outputs"]
    pert = pert_run["outputs"]
    n = len(items)
    div_flags, flip_flags, div_margins, div_ulps, div_steps, min_m_all, ref_ok, pert_ok = [], [], [], [], [], [], [], []
    frac_below = {e: [] for e in [0.01, 0.02, 0.05, 0.10, 0.15, 0.25]}
    rows = []

    for it, r, p in zip(items, ref, pert):
        r_ids, p_ids = r["tok_ids"], p["tok_ids"]
        m_arr = np.array(r["margins"], dtype=np.float64) if r["margins"] else np.array([10.0])
        l_arr = np.array(r["top1_logits"], dtype=np.float64) if r["top1_logits"] else np.array([16.0])
        min_all = float(np.min(m_arr))
        for e in frac_below:
            frac_below[e].append(float(np.mean(m_arr < e)))

        mlen = min(len(r_ids), len(p_ids))
        t_div = None
        for t in range(mlen):
            if r_ids[t] != p_ids[t]:
                t_div = t
                break
        if t_div is None and len(r_ids) != len(p_ids):
            t_div = mlen

        diverged = t_div is not None
        flipped = r["ans"] != p["ans"]
        r_c = r["ans"] == it["gold"]
        p_c = p["ans"] == it["gold"]

        dm_div = float(m_arr[t_div]) if (diverged and t_div < len(m_arr)) else None
        ulp_div = None
        if diverged and dm_div is not None and t_div < len(l_arr):
            ulp_unit = float(np.spacing(np.float16(l_arr[t_div])))
            ulp_div = round(dm_div / max(ulp_unit, 1e-7), 2)
            div_margins.append(dm_div)
            div_ulps.append(ulp_div)
            div_steps.append(t_div)

        div_flags.append(1 if diverged else 0)
        flip_flags.append(1 if flipped else 0)
        min_m_all.append(min_all)
        ref_ok.append(1 if r_c else 0)
        pert_ok.append(1 if p_c else 0)

        rows.append({
            "id": it["id"], "gold": it["gold"], "ref_ans": r["ans"], "pert_ans": p["ans"],
            "ref_ok": r_c, "pert_ok": p_c, "diverged": diverged, "flipped": flipped,
            "t_div": t_div, "ref_len": len(r_ids),
            "margin_at_div": round(dm_div, 5) if dm_div is not None else None,
            "ulp_at_div": ulp_div,
            "min_margin": round(min_all, 5),
        })

    div_y, flip_y = np.array(div_flags), np.array(flip_flags)
    div_auc = float(roc_auc_score(div_y, -np.array(min_m_all))) if (0 < div_y.sum() < n) else 0.5
    flip_auc = float(roc_auc_score(flip_y, -np.array(min_m_all))) if (0 < flip_y.sum() < n) else 0.5
    cov = {}
    for e in [0.01, 0.02, 0.05, 0.10, 0.15, 0.25]:
        cov[str(e)] = {
            "div_caught_pct": round(float(np.mean([m < e for m in div_margins])) * 100.0, 1) if div_margins else 100.0,
            "tok_pct": round(float(np.mean(frac_below[e])) * 100.0, 3),
        }

    sm = {
        "n": n,
        "ref_acc_pct": round(100.0 * float(np.mean(ref_ok)), 1),
        "pert_acc_pct": round(100.0 * float(np.mean(pert_ok)), 1),
        "diverge_pct": round(100.0 * float(np.mean(div_flags)), 1),
        "ans_flip_pct": round(100.0 * float(np.mean(flip_flags)), 1),
        "bit_exact_pct": round(100.0 * (1.0 - float(np.mean(div_flags))), 1),
        "n_div": int(div_y.sum()),
        "n_flip": int(flip_y.sum()),
        "med_margin_at_div": round(float(np.median(div_margins)), 5) if div_margins else None,
        "max_margin_at_div": round(float(np.max(div_margins)), 5) if div_margins else None,
        "med_ulp_at_div": round(float(np.median(div_ulps)), 2) if div_ulps else None,
        "max_ulp_at_div": round(float(np.max(div_ulps)), 2) if div_ulps else None,
        "pct_div_le_1ulp": round(100.0 * float(np.mean([u <= 1.05 for u in div_ulps])), 1) if div_ulps else None,
        "pct_div_le_2ulp": round(100.0 * float(np.mean([u <= 2.05 for u in div_ulps])), 1) if div_ulps else None,
        "div_pred_auroc": round(div_auc, 4),
        "flip_pred_auroc": round(flip_auc, 4),
        "wall_s": pert_run["wall_s"],
        "speedup_vs_bs1": round(ref_run["wall_s"] / max(0.1, pert_run["wall_s"]), 2),
        "gated_pct": pert_run["gated_pct"],
        "gated_steps": pert_run["gated_steps"],
        "token_flips_corrected": pert_run["token_flips_corrected"],
        "gate_coverage": cov,
    }
    print(
        f"  [{label:21s}] Acc={sm['pert_acc_pct']:5.1f}% (Ref={sm['ref_acc_pct']:5.1f}%) | "
        f"BitExact={sm['bit_exact_pct']:5.1f}% ({n - sm['n_div']}/{n}) Flip={sm['ans_flip_pct']:4.1f}% ({sm['n_flip']}) | "
        f"MedM={sm['med_margin_at_div']} MaxM={sm['max_margin_at_div']} <=1ULP={sm['pct_div_le_1ulp']}% | "
        f"Gated={sm['gated_pct']:5.3f}% ({sm['token_flips_corrected']} fixes) Time={sm['wall_s']:5.1f}s ({sm['speedup_vs_bs1']:.2f}x)",
        flush=True,
    )
    return {"summary": sm, "rows": rows}


def run_model(tag: str, repo: str, items_all: List[dict], n_items: int, max_new_tokens: int, style: str):
    t0 = time.time()
    items = items_all[:n_items]
    print(f"\n=========================================================================", flush=True)
    print(f"MODEL: {tag} ({repo}) — N={len(items)}, max_new={max_new_tokens}, style={style}", flush=True)
    print(f"=========================================================================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_ids = build_canonical_prompt_ids(tokenizer, items, style)

    model = AutoModelForCausalLM.from_pretrained(
        repo, torch_dtype=torch.float16, device_map="auto", attn_implementation="sdpa"
    )
    model.eval()

    # Mandatory startup verification!
    run_startup_sanity_check(model, tokenizer, prompt_ids, tag)

    ref_bs1 = custom_greedy_decode(
        model, tokenizer, prompt_ids, batch_size=1, max_new_tokens=max_new_tokens, record_margins=True, mgbid_mode=None
    )
    avg_len = ref_bs1["active_steps"] / max(1, len(items))
    print(f"  [REF_BS1              ] Finished N={len(items)} in {ref_bs1['wall_s']:.1f}s (avg_len={avg_len:.1f} tok)", flush=True)

    pert_bs8 = custom_greedy_decode(model, tokenizer, prompt_ids, batch_size=8, max_new_tokens=max_new_tokens, mgbid_mode=None)
    pert_bs16 = custom_greedy_decode(model, tokenizer, prompt_ids, batch_size=16, max_new_tokens=max_new_tokens, mgbid_mode=None)
    mg_step_010 = custom_greedy_decode(model, tokenizer, prompt_ids, batch_size=8, max_new_tokens=max_new_tokens, mgbid_mode="step", eps=0.10)
    mg_pref_002 = custom_greedy_decode(model, tokenizer, prompt_ids, batch_size=8, max_new_tokens=max_new_tokens, mgbid_mode="prefix", eps=0.02)
    mg_pref_005 = custom_greedy_decode(model, tokenizer, prompt_ids, batch_size=8, max_new_tokens=max_new_tokens, mgbid_mode="prefix", eps=0.05)
    mg_pref_005_b16 = custom_greedy_decode(model, tokenizer, prompt_ids, batch_size=16, max_new_tokens=max_new_tokens, mgbid_mode="prefix", eps=0.05)

    runs = {
        "pert_bs8": evaluate_against_ref(items, ref_bs1, pert_bs8, "PERT_BS8 (raw)"),
        "pert_bs16": evaluate_against_ref(items, ref_bs1, pert_bs16, "PERT_BS16 (raw)"),
        "mgbid_step_010_bs8": evaluate_against_ref(items, ref_bs1, mg_step_010, "MGBID-Step e=0.10 B8"),
        "mgbid_pref_002_bs8": evaluate_against_ref(items, ref_bs1, mg_pref_002, "MGBID-Pref e=0.02 B8"),
        "mgbid_pref_005_bs8": evaluate_against_ref(items, ref_bs1, mg_pref_005, "MGBID-Pref e=0.05 B8"),
        "mgbid_pref_005_bs16": evaluate_against_ref(items, ref_bs1, mg_pref_005_b16, "MGBID-Pref e=0.05 B16"),
    }

    # Adaptive extra threshold eps=0.15 if eps=0.05 hasn't already hit 100.0% bit-exact
    if runs["mgbid_pref_005_bs8"]["summary"]["bit_exact_pct"] < 100.0:
        mg_pref_015 = custom_greedy_decode(model, tokenizer, prompt_ids, batch_size=8, max_new_tokens=max_new_tokens, mgbid_mode="prefix", eps=0.15)
        runs["mgbid_pref_015_bs8"] = evaluate_against_ref(items, ref_bs1, mg_pref_015, "MGBID-Pref e=0.15 B8")

    # Save compact margin distribution summary for Figure 1 (exact empirical CDF of all REF_BS1 margins)
    all_margins = [m for o in ref_bs1["outputs"] for m in o["margins"]]
    all_ulps = [
        round(m / max(float(np.spacing(np.float16(l))), 1e-7), 3)
        for o in ref_bs1["outputs"]
        for m, l in zip(o["margins"], o["top1_logits"])
    ]
    res = {
        "tag": tag,
        "repo": repo,
        "n_items": len(items),
        "max_new_tokens": max_new_tokens,
        "style": style,
        "ref_wall_s": ref_bs1["wall_s"],
        "ref_active_steps": ref_bs1["active_steps"],
        "avg_len": round(avg_len, 1),
        "margin_quantiles": {
            "p001": round(float(np.quantile(all_margins, 0.001)), 5),
            "p005": round(float(np.quantile(all_margins, 0.005)), 5),
            "p01": round(float(np.quantile(all_margins, 0.01)), 5),
            "p05": round(float(np.quantile(all_margins, 0.05)), 5),
            "p25": round(float(np.quantile(all_margins, 0.25)), 5),
            "p50": round(float(np.quantile(all_margins, 0.50)), 5),
            "p75": round(float(np.quantile(all_margins, 0.75)), 5),
        },
        "ulp_trace_frac_le_1": round(100.0 * float(np.mean([u <= 1.05 for u in all_ulps])), 4),
        "ulp_trace_frac_le_2": round(100.0 * float(np.mean([u <= 2.05 for u in all_ulps])), 4),
        "runs": runs,
    }
    out_p = OUT_DIR / f"p12_v3_{tag}.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"DONE {tag} in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


def main():
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    for tag, repo, n_items, max_new, style in MODELS:
        run_model(tag, repo, bench["items"], n_items, max_new, style)


if __name__ == "__main__":
    main()
