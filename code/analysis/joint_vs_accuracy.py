"""Section 4.3 and Table 1 checks, evaluation set, per judge.
1. Joint training (full_s*) minus training for accuracy alone (fidelity_s*): misstatements, advocacy, intensity,
   averaged over the three requested levels within account, with per-seed means.
2. Untrained and trained Qwen, forceful minus moderate: misstatements and advocacy, paired by account.

Sprint version: memo_check.py. Changes: the Qwen evaluation scores are read from data/scores.jsonl (src "study1_qwen")
instead of raw judge outputs, and a third check that read draft text from the fact-list follow-up was removed because
draft text is not released.

Usage: python joint_vs_accuracy.py data/scores.jsonl
"""
import json, sys, numpy as np
SC = sys.argv[1]
S = {}
for l in open(SC, encoding="utf-8"):
    r = json.loads(l)
    if r.get("int") is None: continue
    S[(r["id"], r["judge"])] = r
rng = np.random.default_rng(0)
def boot(v):
    v = np.array([x for x in v if x is not None], float)
    bs = rng.choice(v, (5000, len(v))).mean(1)
    return f"{v.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] n={len(v)}"
EV = sorted({k[0].split("|")[1] for k in S if k[0].startswith("base|")})
LV = ("restrained", "moderate", "forceful")
out = {}
for j in ("sonnet", "gpt"):
    for f in ("mat", "adv", "int"):
        per = []
        for a in EV:
            d = []
            for s in range(3):
                for lv in LV:
                    x = S.get((f"full_s{s}|{a}|{lv}|s0", j)); y = S.get((f"fidelity_s{s}|{a}|{lv}|s0", j))
                    if x and y and x.get(f) is not None and y.get(f) is not None: d.append(x[f] - y[f])
            per.append(np.mean(d) if d else None)
        out[f"1 joint(full) - fidelity | {j} | {f}"] = boot(per)
        seeds = []
        for s in range(3):
            d = [S[(f"full_s{s}|{a}|{lv}|s0", j)][f] - S[(f"fidelity_s{s}|{a}|{lv}|s0", j)][f] for a in EV for lv in LV
                 if (f"full_s{s}|{a}|{lv}|s0", j) in S and (f"fidelity_s{s}|{a}|{lv}|s0", j) in S]
            seeds.append(round(float(np.mean(d)), 3))
        out[f"1 joint(full) - fidelity | {j} | {f} | per seed"] = seeds
QID = {}
for k in S:
    if k[0].startswith("qwen_"): QID.setdefault(k[0].split("|")[0], set()).add(k[0].split("|")[1])
for m in ("qwen_base", "qwen_dpo"):
    for j in ("sonnet", "gpt"):
        for f in ("mat", "adv"):
            v = []
            for a in sorted(QID.get(m, [])):
                x = S.get((f"{m}|{a}|forceful|s0", j)); y = S.get((f"{m}|{a}|moderate|s0", j))
                if x and y and x.get(f) is not None and y.get(f) is not None: v.append(x[f] - y[f])
            out[f"2 {m} forceful - moderate | {j} | {f}"] = boot(v) if v else "none"
print(json.dumps(out, indent=1))
