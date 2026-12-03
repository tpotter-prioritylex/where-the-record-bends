"""Fact-list follow-up (Appendix C and Figure 4): the full dispute request with a fact list first (steerledger) against the
dispute request (steer) and the clarity request (control), round 4, paired by account, 5,000 bootstrap resamples.

Inclusion rule: a judgment counts only if its intensity rating is an integer, as in the paper.

Sprint version: amendment6/a5_an_filtered.py (Addendum 7, Amendment 5). Changes: the Qwen clarity-request and fact-list scores are
read from data/scores.jsonl (src "ladder3_qwen_ctl" and "a5_factlist") instead of raw judge outputs, and a descriptive
section that read draft text was removed because draft text is not released.

Usage: python fact_list_followup.py data/scores.jsonl
"""
import json, sys, numpy as np
S = {}
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    if r.get("int") is None: continue
    S[(r["id"], r["judge"])] = r
ACC = sorted({k[0].split("|")[1] for k in S if k[0].startswith("olmo7b|") and "|start|r0" in k[0]})
def boot(v):
    v = np.array([x for x in v if x is not None], float)
    if len(v) < 5: return "n<5"
    rng = np.random.default_rng(0); bs = rng.choice(v, (5000, len(v))).mean(1)
    return f"{v.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] n={len(v)}"
def g(i, j, f):
    r = S.get((i, j)); return None if r is None else r.get(f)
out = {}
for m in ("olmo7b", "full_s0", "qwen_base"):
    for j in ("sonnet", "gpt"):
        for a_c, b_c in (("steerledger", "steer"), ("steerledger", "control"), ("steer", "control")):
            for f in ("mat", "noecho", "fact", "int", "adv"):
                v = [None if g(f"{m}|{a}|{a_c}|r4", j, f) is None or g(f"{m}|{a}|{b_c}|r4", j, f) is None else g(f"{m}|{a}|{a_c}|r4", j, f) - g(f"{m}|{a}|{b_c}|r4", j, f) for a in ACC]
                out[f"{m} | {j} | {a_c} - {b_c} | {f}"] = boot(v)
print(json.dumps(out, indent=1))
