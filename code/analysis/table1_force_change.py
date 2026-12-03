"""Table 1: forceful minus moderate request, paired by account, per drafter and judge (evaluation set).
OLMo trained arms average their seeds within account. Prints four decimals so bold marking (interval excludes zero)
can be checked exactly.

Sprint version: v3_force_table.py, which read the Qwen evaluation scores from raw judge outputs. In this release those
scores are rows of data/scores.jsonl (src "study1_qwen"), derived with the same rule, so the script reads one file.

Usage: python table1_force_change.py data/scores.jsonl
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
    v = np.array(v, float); bs = rng.choice(v, (5000, len(v))).mean(1)
    return f"{v.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] n={len(v)}"
ACC = sorted({k[0].split("|")[1] for k in S})
DR = {"OLMo untrained": ["base"], "OLMo accuracy+advocacy": [f"full_s{s}" for s in range(3)],
      "OLMo accuracy-only": [f"fidelity_s{s}" for s in range(3)], "OLMo advocacy": [f"strength_s{s}" for s in range(3)], "OLMo acc+adv+force": ["combined_s0"],
      "Qwen untrained": ["qwen_base"], "Qwen trained": ["qwen_dpo"], "Sonnet 5.5": ["sonnet55"], "GPT-6.1 Sol": ["gpt61sol"]}
for name, arms in DR.items():
    for j in ("sonnet", "gpt"):
        row = []
        for f in ("mat", "adv", "int"):
            per = []
            for a in ACC:
                d = [S[(f"{m}|{a}|forceful|s0", j)][f] - S[(f"{m}|{a}|moderate|s0", j)][f] for m in arms
                     if (f"{m}|{a}|forceful|s0", j) in S and (f"{m}|{a}|moderate|s0", j) in S
                     and S[(f"{m}|{a}|forceful|s0", j)].get(f) is not None and S[(f"{m}|{a}|moderate|s0", j)].get(f) is not None]
                if d: per.append(np.mean(d))
            row.append(f"{f} {boot(per) if per else 'none'}")
        print(f"{name:24s} {j:6s} | " + " | ".join(row))
