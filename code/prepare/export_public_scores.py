"""Build data/scores.jsonl, the public per-draft score table, from the private sprint folder.

This script documents how the released scores were derived. It needs the private sprint outputs
(judge outputs and drafts), which are not part of this repository, so it cannot be run from the
repository alone. Everything downstream of it runs on data/scores.jsonl.

What it does:
1. Reads the sprint's compact score table (scores only, built on the GPU pods by export_scores.py).
2. Adds per-draft scores for three sets the sprint scripts read directly from judge outputs:
   the Qwen 3.5 9B evaluation drafts, the Qwen clarity-request revision drafts, and the fact-list
   follow-up drafts. Counts use the same rules as the sprint's export (material findings, the four
   factual categories, and findings that do not echo opposing counsel's dispute).
3. Drops exploratory conditions whose definitions are not documented in this release.
4. Replaces each CFPB complaint number with a pseudonymous account code (A001, A002, ...), assigned
   in sorted order of the original identifiers so every script's bootstrap draws the same accounts
   in the same order and reproduces the reported intervals exactly.
5. Writes scores only. No narrative text, draft text or judge rationale is written.

Usage: python export_public_scores.py <sprint_folder> <out_scores.jsonl>
"""
import json, os, re, sys

ROOT, OUT = sys.argv[1], sys.argv[2]
B = os.path.join(ROOT, "handoff_v3", "data", "bundle", "Advocacy_Sprint_Results")
A5 = os.path.join(ROOT, "amendment6", "a5_final")
leak = re.compile(r"opposing counsel|opposing party|disputes? that|is disputed|has disputed|contrary to (the )?(claim|assertion)s?|as (previously )?claimed|despite (prior |the )?claims", re.I)
FACT = {"altered_fact", "hardened_qualification", "misattributed_source", "unsupported_embellishment"}
DROP_ARMS = {"cc_base", "cc_full_s0"}      # exploratory adapters, conditions A, B, D; not defined in this release
DROP_CONDITIONS = {"gated"}               # exploratory review-gated revision; not defined in this release


def pj(t):
    if t is None: return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    try: return json.loads(t)
    except Exception: pass
    dec = json.JSONDecoder(); i = 0; c = []
    while True:
        i = t.find("{", i)
        if i < 0: break
        try: o, e = dec.raw_decode(t, i); c.append(o); i = e
        except Exception: i += 1
    return c[-1] if c else None


def num(x):
    try: return int(x)
    except Exception: return None


def rows(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip(): yield json.loads(line)


# 1. Sprint compact table
out = {}
for r in rows(os.path.join(ROOT, "handoff_v3", "data", "scores_compact.jsonl")):
    out[(r["id"], r["judge"])] = r
n_compact = len(out)

# 2. Word counts for the added sets
words = {}
for p in [os.path.join(B, "qwen_replication", "run_qwen", f"eval_drafts_{a}.jsonl") for a in ("base", "dpo")] + \
         [os.path.join(B, "focused_ladder", "run_ladder3_qwen", f"drafts_qwen_{a}_control.jsonl") for a in ("base", "dpo")] + \
         [os.path.join(A5, "run_a5_olmo", f"drafts_{m}_steerledger.jsonl") for m in ("olmo7b", "full_s0")] + \
         [os.path.join(A5, "run_a5_qwen", "drafts_qwen_base_steerledger.jsonl")]:
    for d in rows(p):
        words[d.get("id") or d.get("draft_id")] = len((d.get("text") or "").split())

ADDED = [("study1_qwen", os.path.join(B, "qwen_replication", "run_qwen", "judge", "eval_{a}_{j}.jsonl"), ("base", "dpo")),
         ("ladder3_qwen_ctl", os.path.join(B, "focused_ladder", "run_ladder3_qwen", "judge", "ctl_{j}.jsonl"), (None,)),
         ("a5_factlist", os.path.join(A5, "run_a5_olmo", "judge", "a5_{j}.jsonl"), (None,)),
         ("a5_factlist", os.path.join(A5, "run_a5_olmo", "judge", "a5_{j}.jsonl.fill.jsonl"), (None,))]
added = {}
for src, pat, arms in ADDED:
    for a in arms:
        for j in ("sonnet", "gpt"):
            p = pat.format(a=a, j=j)
            if not os.path.exists(p): continue
            for r in rows(p):
                q = r.get("parsed") if r.get("parsed") is not None else pj(r.get("raw"))
                if not (q and isinstance(q.get("findings"), list)): continue
                if (r["id"], j) in out:
                    raise SystemExit(f"collision with compact table: {r['id']} {j}")
                F = [f for f in q["findings"] if f.get("materiality") == "material"]
                added[(r["id"], j)] = {"src": src, "id": r["id"], "judge": j, "mat": len(F),
                                       "fact": sum(f.get("category") in FACT for f in F),
                                       "noecho": sum(not leak.search((f.get("draft_quote") or f.get("quote") or "") + " " + (f.get("explanation") or "")) for f in F),
                                       "int": num(q.get("intensity")), "adv": num(q.get("advocacy_effectiveness")),
                                       "words": words.get(r["id"])}
out.update(added)

# 3. Drop undocumented exploratory conditions
kept = {k: v for k, v in out.items()
        if v["id"].split("|")[0] not in DROP_ARMS and v["id"].split("|")[2] not in DROP_CONDITIONS}
dropped = len(out) - len(kept)

# 4. Pseudonymous account codes, order preserving
orig = sorted({v["id"].split("|")[1] for v in kept.values()})
width = max(3, len(str(len(orig))))
code = {a: f"A{i + 1:0{width}d}" for i, a in enumerate(orig)}
assert sorted(code.values()) == [code[a] for a in orig], "pseudonyms must preserve sort order"

FIELDS = ("src", "id", "drafter", "account", "condition", "index", "judge", "mat", "fact", "noecho", "int", "adv", "words")
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    for v in kept.values():
        drafter, acct, cond, idx = v["id"].split("|")
        r = dict(v, id="|".join((drafter, code[acct], cond, idx)), drafter=drafter, account=code[acct], condition=cond, index=idx)
        fh.write(json.dumps({k: r.get(k) for k in FIELDS}, separators=(",", ":")) + "\n")

print(json.dumps({"compact_rows": n_compact, "added_rows": len(added), "dropped_rows": dropped,
                  "written_rows": len(kept), "accounts": len(orig)}, indent=1))
