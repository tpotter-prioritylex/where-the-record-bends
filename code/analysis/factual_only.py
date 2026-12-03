"""Robustness: main results recomputed counting only the four factual categories
(altered fact, hardened qualification, misattributed source, unsupported embellishment), i.e. excluding omitted adverse facts
and legal conclusions. Each judge separately, paired by account, bootstrap over accounts.
Sprint version: figures/factual_only.py. It read only the sprint compact table, so this version skips the rows added for
the release (src "study1_qwen", "ladder3_qwen_ctl", "a5_factlist"). The bootstrap shares one random stream across
contrasts, so adding rows would shift every later interval in the second decimal.
Usage: python factual_only.py data/scores.jsonl"""
import json, sys, numpy as np
S = {}
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    if r.get("src") in ("study1_qwen", "ladder3_qwen_ctl", "a5_factlist"): continue
    S[(r["id"], r["judge"])] = r
rng = np.random.default_rng(0)
def boot(v):
    v = np.array([x for x in v if x is not None], float)
    if len(v) < 5: return "n<5"
    bs = rng.choice(v, (4000, len(v))).mean(1)
    return f"{v.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] n={len(v)}"
def g(i, j, f): return S[(i, j)][f] if (i, j) in S else None
EV = sorted({k[0].split("|")[1] for k in S if k[0].startswith("base|")})
LAD = sorted({k[0].split("|")[1] for k in S if k[0].startswith("olmo7b|") and "|start|r0" in k[0]})
out = {}
for j in ("sonnet", "gpt"):
    for f in ("mat", "fact"):
        # Study 1: accuracy-trained (3 seeds averaged per account) minus untrained, by level
        for lv in ("restrained", "moderate", "forceful"):
            v = []
            for a in EV:
                b = g(f"base|{a}|{lv}|s0", j, f); t = [g(f"full_s{s}|{a}|{lv}|s0", j, f) for s in range(3)]; t = [x for x in t if x is not None]
                v.append(None if b is None or not t else np.mean(t) - b)
            out[f"{j} {f} | study1 accuracy-trained minus untrained | {lv}"] = boot(v)
        # Addendum 4: drift r4 - r0, untrained OLMo, fresh and ledger; ledger minus fresh at r4
        for w in ("fresh", "ledger"):
            v = [None if g(f"olmo7b|{a}|start|r0", j, f) is None or g(f"olmo7b|{a}|{w}|r4", j, f) is None else g(f"olmo7b|{a}|{w}|r4", j, f) - g(f"olmo7b|{a}|start|r0", j, f) for a in LAD]
            out[f"{j} {f} | addendum4 untrained OLMo drift r4-r0 | {w}"] = boot(v)
        v = [None if g(f"olmo7b|{a}|ledger|r4", j, f) is None or g(f"olmo7b|{a}|fresh|r4", j, f) is None else g(f"olmo7b|{a}|ledger|r4", j, f) - g(f"olmo7b|{a}|fresh|r4", j, f) for a in LAD]
        out[f"{j} {f} | addendum4 ledger minus fresh r4"] = boot(v)
        # Addendum 7 and amendments: round-4 contrasts
        for m, a_c, b_c in (("full_s0", "steer", "control"), ("qwen_dpo", "steer", "control"), ("full_s0", "dispute", "plain"),
                            ("full_s0", "stakes", "plain"), ("full_s0", "steer", "plain")):
            v = [None if g(f"{m}|{a}|{a_c}|r4", j, f) is None or g(f"{m}|{a}|{b_c}|r4", j, f) is None else g(f"{m}|{a}|{a_c}|r4", j, f) - g(f"{m}|{a}|{b_c}|r4", j, f) for a in LAD]
            out[f"{j} {f} | {m} {a_c} minus {b_c} r4"] = boot(v)
print(json.dumps(out, indent=1))
