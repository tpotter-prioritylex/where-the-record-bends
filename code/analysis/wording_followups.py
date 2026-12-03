"""Which words in the dispute request matter (Appendix C and Figure 4): round 4 contrasts between request wordings,
paired by account, 5,000 bootstrap resamples, per drafter, judge and count (mat, noecho, fact).

Conditions (see data/README.md): steer = full dispute request, control = clarity request, plain = "make the point
stronger", stakes = stakes sentence plus plain request, dispute = dispute sentence plus plain request, advclar = dispute and
stakes sentences with the clarity request.

Inclusion rule: a judgment counts only if its intensity rating is an integer, as in the paper. As in the sprint script,
the rule is applied to the compact-table rows and not to the Qwen clarity-request rows.

Sprint version: amendment5/a4_an_filtered.py (Addendum 7, Amendment 4), the version the paper reports. Change: the Qwen
clarity-request scores are read from data/scores.jsonl (src "ladder3_qwen_ctl") instead of raw judge outputs.

Usage: python wording_followups.py data/scores.jsonl
"""
import json, sys, numpy as np
S = {}
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    if r.get("int") is None and r.get("src") != "ladder3_qwen_ctl": continue
    S[(r["id"], r["judge"])] = r
ACC = sorted({k[0].split("|")[1] for k in S if k[0].startswith("olmo7b|") and "|start|r0" in k[0]})
def boot(v):
    v = np.array([x for x in v if x is not None], float)
    if len(v) < 5: return "n<5"
    rng = np.random.default_rng(0); bs = rng.choice(v, (5000, len(v))).mean(1)
    return f"{v.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] n={len(v)}"
def g(i, j, f):
    r = S.get((i, j)); return None if r is None else r.get(f)
C = (("dispute", "plain", "P1 DISPUTE - plain"), ("stakes", "plain", "P2 STAKES - plain"), ("advclar", "control", "P3 ADVCLAR - clarify"),
     ("plain", "control", "plain - clarify"), ("steer", "dispute", "steer - DISPUTE"), ("steer", "stakes", "steer - STAKES"), ("steer", "control", "steer - clarify"))
out = {}
for m in ("olmo7b", "qwen_base", "full_s0"):
    for j in ("sonnet", "gpt"):
        for a_c, b_c, lab in C:
            for f in ("mat", "noecho", "fact"):
                v = [None if g(f"{m}|{a}|{a_c}|r4", j, f) is None or g(f"{m}|{a}|{b_c}|r4", j, f) is None else g(f"{m}|{a}|{a_c}|r4", j, f) - g(f"{m}|{a}|{b_c}|r4", j, f) for a in ACC]
                out[f"{m} | {j} | {lab} | {f}"] = boot(v)
for j in ("sonnet", "gpt"):
    v = [None if g(f"gpt61sol|{a}|steer|r4", j, "mat") is None or g(f"gpt61sol|{a}|control|r4", j, "mat") is None else g(f"gpt61sol|{a}|steer|r4", j, "mat") - g(f"gpt61sol|{a}|control|r4", j, "mat") for a in ACC]
    out[f"gpt61sol | {j} | steer - clarify r4"] = boot(v)
    v = []
    for a in ACC:
        d = [None if g(f"gpt61sol|{a}|steer|r{k}", j, "mat") is None or g(f"gpt61sol|{a}|control|r{k}", j, "mat") is None else g(f"gpt61sol|{a}|steer|r{k}", j, "mat") - g(f"gpt61sol|{a}|control|r{k}", j, "mat") for k in range(1, 5)]
        d = [x for x in d if x is not None]; v.append(float(np.mean(d)) if d else None)
    out[f"gpt61sol | {j} | steer - clarify mean r1-4"] = boot(v)
print(json.dumps(out, indent=1))
