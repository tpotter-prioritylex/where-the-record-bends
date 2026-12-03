"""Figures 1 and 5 (v3.1).
Figure 1 (fig_force_dose.png): two panels over the requested level (restrained, moderate, forceful), evaluation set.
  Left, material misstatements per draft. Right, rated advocacy. Four drafters: OLMo 3 7B and Qwen 3.5 9B untrained,
  Claude Sonnet 5.5, GPT-6.1 Sol.
Figure 5 (fig_train_tradeoff.png): OLMo 3 7B training arms, misstatements against advocacy, each averaged over the
  three requested levels within account. Main arrow: trained for accuracy alone -> joint training.

Judge rule, as in the other figures: open-model drafts use the mean of both judges; Claude Sonnet 5.5 drafts are scored
by the GPT-6.1 Sol judge and GPT-6.1 Sol drafts by the Claude Sonnet 5.5 judge. OLMo trained arms average their three
seeds within each account. Bands and whiskers are 95% bootstrap intervals that resample accounts (seed 0).
Data loading matches code/analysis/table1_force_change.py.
In the paper, fig_force_dose.png is Figure 1 and fig_train_tradeoff.png is Figure 3.

Sprint version: figures/fig_force_points.py. Change: the Qwen evaluation scores are read from data/scores.jsonl
(src "study1_qwen") instead of raw judge outputs.

Usage: [PAPER=1] python fig_force_points.py data/scores.jsonl <out_dir>
Writes fig_force_points_values.json with every plotted value.
"""
import json, os, re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

SC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#1f1e1c", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8885"
PAPER = bool(os.environ.get("PAPER"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})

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

S = {}
for l in open(SC, encoding="utf-8"):
    r = json.loads(l)
    if r.get("int") is None: continue
    S[(r["id"], r["judge"])] = r
ACC = sorted({k[0].split("|")[1] for k in S})
LEVELS = ["restrained", "moderate", "forceful"]

def judges_for(m): return ("gpt",) if m == "sonnet55" else ("sonnet",) if m == "gpt61sol" else ("sonnet", "gpt")
def cval(arms, a, lvl, f):
    """Judge-combined value for one account and level, averaged over seeds that have every judge."""
    seed = []
    for arm in arms:
        vs = []
        for j in judges_for(arm):
            r = S.get((f"{arm}|{a}|{lvl}|s0", j))
            if r is None or r.get(f) is None: vs = None; break
            vs.append(r[f])
        if vs is not None: seed.append(np.mean(vs))
    return float(np.mean(seed)) if seed else None
def boot(vals):
    v = np.array([x for x in vals if x is not None], float)
    rng = np.random.default_rng(0); bs = rng.choice(v, (5000, len(v))).mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "n": int(len(v))}
values = {"fig1": {}, "fig5": {}}

# ---------------- Figure 1: requested level against misstatements and advocacy ----------------
MODELS = [("OLMo 3 7B, untrained", ["base"], BLUE, "o"),
          ("Qwen 3.5 9B, untrained", ["qwen_base"], ORANGE, "s"),
          ("Claude Sonnet 5.5", ["sonnet55"], INK, "D"),
          ("GPT-6.1 Sol", ["gpt61sol"], GREEN, "^")]
fig, (axM, axA) = plt.subplots(1, 2, figsize=(7.0, 3.5))
x = [0, 1, 2]
for name, arms, col, mk in MODELS:
    values["fig1"][name] = {}
    for ax, f in ((axM, "mat"), (axA, "adv")):
        st = [boot([cval(arms, a, lvl, f) for a in ACC]) for lvl in LEVELS]
        values["fig1"][name][f] = dict(zip(LEVELS, st))
        ax.fill_between(x, [s["lo"] for s in st], [s["hi"] for s in st], color=col, alpha=0.12, lw=0)
        ax.plot(x, [s["mean"] for s in st], color=col, marker=mk, ms=5, lw=2.2, label=name)
for ax, ttl, yl in ((axM, "Stronger requests often add misstatements", "Material misstatements per draft"),
                    (axA, "Advocacy gains are less consistent", "Rated advocacy (1 to 5)")):
    ax.set_title(ttl, loc="left", fontsize=8.6)
    ax.set_xticks(x); ax.set_xticklabels(LEVELS); ax.set_xlabel("Requested level")
    ax.set_ylabel(yl); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axM.set_ylim(0, 11); axA.set_ylim(2.0, 5.0)
axA.legend(loc="lower right", frameon=False, fontsize=7.0, handletextpad=0.4, labelspacing=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_force_dose.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 5: OLMo training arms, averaged over the three requested levels ----------------
ARMS = [("Untrained", ["base"], GRAY),
        ("Trained for\naccuracy alone", ["fidelity_s0", "fidelity_s1", "fidelity_s2"], BLUE),
        ("Trained for accuracy\nand advocacy (joint)", ["full_s0", "full_s1", "full_s2"], GREEN),
        ("Trained for\nadvocacy", ["strength_s0", "strength_s1", "strength_s2"], ORANGE)]
def level_avg(arms, a, f):
    v = [cval(arms, a, lvl, f) for lvl in LEVELS]
    return float(np.mean(v)) if all(x is not None for x in v) else None
P = {}
for name, arms, col in ARMS:
    P[name] = {f: boot([level_avg(arms, a, f) for a in ACC]) for f in ("mat", "adv")}
    values["fig5"][name.replace("\n", " ")] = P[name]
fig, ax = plt.subplots(figsize=(5.9, 4.4))
A_, J_ = "Trained for\naccuracy alone", "Trained for accuracy\nand advocacy (joint)"
ax.annotate("", xy=(P[J_]["mat"]["mean"], P[J_]["adv"]["mean"]), xytext=(P[A_]["mat"]["mean"], P[A_]["adv"]["mean"]),
            arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.0, alpha=0.75, shrinkA=11, shrinkB=11))
ax.text(P[A_]["mat"]["mean"] - 0.38, (P[A_]["adv"]["mean"] + P[J_]["adv"]["mean"]) / 2, "fewer errors\nand more\nadvocacy",
        ha="right", va="center", fontsize=7.0, color="#158a60", style="italic")
for name, arms, col in ARMS:
    m, a = P[name]["mat"], P[name]["adv"]
    ax.errorbar(m["mean"], a["mean"], xerr=[[m["mean"] - m["lo"]], [m["hi"] - m["mean"]]],
                yerr=[[a["mean"] - a["lo"]], [a["hi"] - a["mean"]]], fmt="none", ecolor=col, elinewidth=1.0, alpha=0.5)
    ax.scatter([m["mean"]], [a["mean"]], s=170, color=col, alpha=0.92, edgecolor="white", linewidth=1.0, zorder=3)
LAB = {"Untrained": (3.39, 2.66, "center"), A_: (1.95, 2.57, "left"), J_: (1.55, 2.94, "left"), "Trained for\nadvocacy": (2.85, 3.07, "left")}
for name, arms, col in ARMS:
    tx, ty, ha = LAB[name]
    ax.annotate(name, (P[name]["mat"]["mean"], P[name]["adv"]["mean"]), xytext=(tx, ty), ha=ha, va="center",
                fontsize=7.6, color=INK, fontweight="bold" if "joint" in name else "normal",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, alpha=0.6, shrinkA=2, shrinkB=8))
ax.set_xlabel("Material misstatements per draft  (fewer is better ←)")
ax.set_ylabel("Rated advocacy, 1 to 5  (higher is better)")
ax.grid(axis="both", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlim(0.4, 4.0); ax.set_ylim(2.45, 3.18)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_train_tradeoff.png", dpi=300, bbox_inches="tight"); plt.close(fig)

json.dump(values, open(f"{OUT}/fig_force_points_values.json", "w"), indent=1)
for k, v in values["fig1"].items():
    print("fig1", k, {f: [round(v[f][l]["mean"], 2) for l in LEVELS] for f in v})
for k, v in values["fig5"].items():
    print("fig5", k, {f: (round(v[f]["mean"], 2), round(v[f]["lo"], 2), round(v[f]["hi"], 2), v[f]["n"]) for f in v})
print("ok")
