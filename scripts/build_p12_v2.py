"""
Project #12 v2 Clean Multi-Step Math Benchmark (`margin-gated-determinism`):
Builds N = 48 concise 2-to-3-step exact-integer math/word problems that RLVR & reasoning models
(DeepSeek-R1-Distill-1.5B, Qwen3-4B, Phi-4-mini-reasoning) solve cleanly within 320-384 tokens
(high accuracy, low truncation) while generating rich 150-350 token `<think>` trajectories!
"""
import json, random
from pathlib import Path

OUT_PATH = Path(r"E:\wsp-modal-backup\wave2\margin-gated-determinism\benchmark_p12_v2.json")

rng = random.Random(20261228)
items = []
for i in range(48):
    k = i % 4
    if k == 0:
        a = rng.randint(14, 48)
        b = rng.randint(12, 39)
        c = rng.randint(3, 9)
        ans = (a + b) * c
        q = f"A bakery makes {a} croissants and {b} muffins each morning. Over {c} mornings, how many pastries does it make in total? Be concise and put your final integer inside \\boxed{{}}."
    elif k == 1:
        p = rng.randint(40, 120) * 2
        disc = rng.choice([10, 20, 25])
        if (p * disc) % 100 != 0:
            p = (p // 20) * 20
        fee = rng.randint(7, 29)
        ans = p - (p * disc) // 100 + fee
        q = f"A jacket costs ${p}. After a {disc}% discount, a flat ${fee} shipping fee is added. What is the final price in dollars? Be concise and put your final integer inside \\boxed{{}}."
    elif k == 2:
        x = rng.randint(7, 29)
        m = rng.randint(3, 7)
        add = rng.randint(5, 25)
        rhs = m * x + add
        ans = 2 * x + 5
        q = f"If {m}x + {add} = {rhs}, what is the exact integer value of 2x + 5? Be concise and put your final integer inside \\boxed{{}}."
    else:
        n1 = rng.randint(6, 18)
        n2 = rng.randint(4, 14)
        sub = rng.randint(5, 25)
        ans = n1 * n1 + n2 * 3 - sub
        q = f"Compute the exact integer value of {n1}^2 + 3*{n2} - {sub}. Be concise and put your final integer inside \\boxed{{}}."
    items.append({"id": f"m_{i:02d}", "kind": k, "prompt": q, "gold": str(ans)})

OUT_PATH.write_text(json.dumps({"name": "p12-mgbid-math-48", "n_items": len(items), "items": items}, indent=2), encoding="utf-8")
print(f"Wrote {len(items)} concise exact-integer reasoning tasks -> {OUT_PATH}")
