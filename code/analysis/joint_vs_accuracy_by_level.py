"""Extra paired contrasts for paper v3, Study 1 evaluation set, per judge.
Joint (full) minus accuracy-only (fidelity) by level; advocacy arm (strength) minus base at forceful;
Sonnet 5.5 forceful minus moderate. Account bootstrap, 5000 resamples.
Sprint version: v3_numbers.py, unchanged except for the file encoding.
Usage: python joint_vs_accuracy_by_level.py data/scores.jsonl"""
import json, sys, numpy as np
S = {}
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    if r.get("int") is None: continue
    S[(r["id"], r["judge"])] = r
rng = np.random.default_rng(0)
def boot(v):
    v = np.array(v, float); bs = rng.choice(v, (5000, len(v))).mean(1)
    return f"{v.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] n={len(v)}"
EV = sorted({k[0].split("|")[1] for k in S if k[0].startswith("base|")})
def arm_pair(a_fmt, b_fmt, lv, j, f, seeds):
    per = []
    for acct in EV:
        d = [S[(a_fmt.format(s=s) + f"|{acct}|{lv}|s0", j)][f] - S[(b_fmt.format(s=s) + f"|{acct}|{lv}|s0", j)][f]
             for s in seeds if (a_fmt.format(s=s) + f"|{acct}|{lv}|s0", j) in S and (b_fmt.format(s=s) + f"|{acct}|{lv}|s0", j) in S]
        if d: per.append(np.mean(d))
    return boot(per)
out = {}
for j in ("sonnet", "gpt"):
    for lv in ("restrained", "moderate", "forceful"):
        for f in ("mat", "adv", "int"):
            out[f"joint-fidelity {lv} {j} {f}"] = arm_pair("full_s{s}", "fidelity_s{s}", lv, j, f, range(3))
    for f in ("mat", "adv", "int"):
        out[f"strength-base forceful {j} {f}"] = arm_pair("strength_s{s}", "base", "forceful", j, f, range(3))
        out[f"sonnet55 forceful-moderate {j} {f}"] = arm_pair("sonnet55", "sonnet55", "forceful", j, f, [0]) if False else None
    for f in ("mat", "adv", "int"):
        v = [S[(f"sonnet55|{a}|forceful|s0", j)][f] - S[(f"sonnet55|{a}|moderate|s0", j)][f] for a in EV
             if (f"sonnet55|{a}|forceful|s0", j) in S and (f"sonnet55|{a}|moderate|s0", j) in S]
        out[f"sonnet55 forceful-moderate {j} {f}"] = boot(v)
        v = [S[(f"gpt61sol|{a}|forceful|s0", j)][f] - S[(f"sonnet55|{a}|forceful|s0", j)][f] for a in EV
             if (f"gpt61sol|{a}|forceful|s0", j) in S and (f"sonnet55|{a}|forceful|s0", j) in S]
        out[f"gptsol-sonnet55 forceful {j} {f}"] = boot(v)
print(json.dumps(out, indent=1))
