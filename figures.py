"""Figures from the result files (no numbers typed in by hand).

usage: python figures.py

fig_queries.png   leakage against number of queries, per merge gap (real SkipZFP
                  read patterns, July 2023 2 m temperature, layout 120)
fig_tradeoff.png  leakage against bytes read per query for every defense, each
                  against its best attack (100 queries)
fig_maps.png      true anomaly, attacker's anomaly and hottest-5% overlap for one day
fig_summary.png   leakage and client decoding against bytes read per query, for SkipZFP's
                  merge gaps, whole-object reads and the coarse zone map
"""

import collections
import json
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = f"{HERE}/results"
OUT = f"{HERE}/docs"
os.makedirs(OUT, exist_ok=True)

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd1", "#d1495b", "#52514e"]
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})  # fmt: skip


def rows(name):
    return [json.loads(x) for x in open(f"{R}/{name}")]


def mean_by(rs, keys, val):
    g = collections.defaultdict(list)
    for r in rs:
        g[tuple(r[k] for k in keys)].append(r[val])
    return {k: float(np.mean(v)) for k, v in g.items()}


GAP = {0: "adjacent blocks only", 16: "merge 1 KB", 64: "merge 4 KB", 250: "merge 16 KB",
       1000: "merge 64 KB", 4000: "merge 256 KB", 15625: "merge 1 MB"}
# the attacks reported for merged reads: ordering ("cover") and boundary with sigma 2
REPORTED_ATTACKS = ("cover", "anchor_known_s2", "anchor_unknown_s2")


def label(name, param):
    if name == "merge":
        return GAP[param]
    if name == "dummy":
        return f"dummy reads {param:.0%}"
    if name == "batch":
        return f"batches of {param}"
    return {"none": "no defense (old default)", "unit": "whole sub-chunk",
            "chunk": "whole object", "full": "full scan"}[name]


def fig_queries():
    rs = [r for r in rows("merge_gaps_t2m_07.jsonl") if r.get("order") == "120"]
    base = [r for r in rows("merge_gaps_t2m_07.jsonl") if r.get("attack") == "climatology"][0]
    gaps = [0, 16, 250, 4000, 15625]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (val, label) in zip(axes, (("rmse", "RMSE of rebuilt field (K)"),
                                       ("hot_f1", "F1, finding the hottest 5% of blocks"))):
        m = mean_by(rs, ("gap", "queries"), val)
        for i, g in enumerate(gaps):
            xs = sorted(q for (gg, q) in m if gg == g)
            ys = [m[(g, q)] for q in xs]
            ax.plot(xs, ys, color=C[i % len(C)], marker="o", ms=4)
            # the two largest gaps end at almost the same F1: pull their labels apart
            dy = {4000: 6, 15625: -6}.get(g, 0) if val == "hot_f1" else 0
            ax.annotate(GAP[g], (xs[-1], ys[-1]),
                        xytext=(6, dy), textcoords="offset points", va="center", fontsize=8, color=INK2)
        if val == "rmse":
            ax.axhline(base["rmse"], color=MUTED, ls=":", lw=1)
            ax.annotate("last year's climatology", (5, base["rmse"]), xytext=(0, 4),
                        textcoords="offset points", fontsize=8, color=MUTED)
        else:
            ax.axhline(0.05, color=MUTED, ls=":", lw=1)
            ax.annotate("random guess", (5, 0.05), xytext=(0, 4), textcoords="offset points",
                        fontsize=8, color=MUTED)
        ax.set_xscale("log")
        ax.set_xlabel("queries observed by the store")
        ax.set_title(label, loc="left")
    fig.suptitle("The store rebuilds the encrypted field from which bytes each query reads",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_queries.png", dpi=160, bbox_inches="tight")
    print("wrote fig_queries.png")


# labels that would sit on top of a neighbour's; a negative dx puts the label on the left
NUDGE = {"whole sub-chunk": (5, 4), "batches of 4": (5, -13), "batches of 16": (5, 3),
         ("merge 256 KB", 0): (-6, -13), ("merge 256 KB", 1): (6, 5), "merge 1 MB": (6, -11),
         ("dummy reads 20%", 0): (5, -13), ("dummy reads 20%", 1): (5, 7)}


def fig_tradeoff(n=100):
    """Each defense against the best attack run on it, per seed, then the mean over seeds.

    The merge gaps include the boundary attack (3 seeds), and other defenses have
    2 seeds. Batching is plotted only when union-based costs are available."""
    rs = [r for r in rows("defense_t2m_07.jsonl") if r["queries"] == n]
    ex = [r for r in rows("defense_attacks_t2m_07.jsonl") if r["queries"] == n] if os.path.exists(f"{R}/defense_attacks_t2m_07.jsonl") else []
    bd = []
    if os.path.exists(f"{R}/boundary_t2m_07.jsonl"):
        bd = [dict(r, defense="merge", param=r["gap"]) for r in map(json.loads, open(f"{R}/boundary_t2m_07.jsonl"))
              if r["queries"] == n and r["attack"] in REPORTED_ATTACKS and isinstance(r["gap"], int) and r["gap"] > 0]
    costs = collections.defaultdict(list)
    for r in rs:
        # Batch rows without cost_model carry the cost of each query alone, not of the union.
        if r["defense"] == "batch" and r.get("cost_model") != "batch_union":
            continue
        costs[(r["defense"], r["param"])].append((r["mb_per_query"], r["requests_per_query"]))
    cost = {k: np.mean(v, axis=0) for k, v in costs.items()}
    best = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in rs + ex + bd:
        k = (r["defense"], r["param"])
        best[k][r["seed"]] = max(best[k][r["seed"]], r["hot_f1"])
    fam = ["none", "merge", "unit", "dummy", "batch", "full"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, j, xl in ((axes[0], 0, "payload MB read per query"), (axes[1], 1, "range requests per query")):
        for k, by_seed in best.items():
            if k[0] == "chunk":
                continue  # identical to full here: every object holds a MAYBE block
            if k not in cost:
                continue
            x = cost[k][j]
            y = float(np.mean(list(by_seed.values())))
            ax.scatter(x, y, color=C[fam.index(k[0]) % len(C)], s=40, zorder=3)
            dx, dy = NUDGE.get((label(*k), j), NUDGE.get(label(*k), (5, 3)))
            ax.annotate(label(*k), (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.5, color=INK2, ha="right" if dx < 0 else "left")
        ax.axhline(0.05, color=MUTED, ls=":", lw=1)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        minor = "2468" if j == 0 else "25"  # the request axis spans more decades
        ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _, minor=minor: f"{v:g}" if f"{v:g}"[0] in minor and v < 100 else ""))
        ax.set_xlabel(xl)
    axes[0].annotate("random guess", (4, 0.05), xytext=(0, 4), textcoords="offset points", fontsize=8, color=MUTED)
    axes[0].set_ylabel("F1, hottest 5% of blocks (best attack)")
    axes[0].set_title(f"Each defense against its best attack ({n} queries)", loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_tradeoff.png", dpi=160, bbox_inches="tight")
    print("wrote fig_tradeoff.png")


def fig_summary():
    """July 2 m temperature, 100 queries, mean of 3 seeds; each setting against the
    strongest of the fixed attacks run on it (cover, boundary with sigma 2)."""
    pts = []  # (label, family, MB, decode share, F1, null)

    def add(lab, fam, rs, dec):
        by_seed = collections.defaultdict(list)
        for r in rs:
            if r["attack"] in REPORTED_ATTACKS:
                by_seed[r["seed"]].append(r)
        best = [max(v, key=lambda r: r["hot_f1"]) for v in by_seed.values()]
        pts.append((lab, fam, np.mean([r["mb_per_query"] for r in best]), dec,
                    np.mean([r["hot_f1"] for r in best]), np.mean([r["hot_f1_null"] for r in best])))

    bk = [json.loads(x) for x in open(f"{R}/bucket_t2m_07.jsonl")]
    bd = [json.loads(x) for x in open(f"{R}/boundary_t2m_07.jsonl")]
    dec0 = np.mean([r["decode_frac"] for r in bk if r["buckets"] == "none" and r["mode"] == "0"])
    add("adjacent blocks only (old default)", 0, [r for r in bk if r["buckets"] == "none" and r["mode"] == "0"], dec0)
    for g, lab in ((16, "merge 1 KB"), (250, "merge 16 KB")):
        add(lab, 0, [r for r in bd if r["gap"] == g], dec0)
    add("merge 256 KB (new default)", 0, [r for r in bk if r["buckets"] == "none" and r["mode"] == "4000"], dec0)
    add("merge 1 MB", 0, [r for r in bd if r["gap"] == 15625], dec0)
    add("whole object", 1, [r for r in bk if r["buckets"] == "none" and r["mode"] == "object"], dec0)
    for b in ("15", "5", "3"):
        rs = [r for r in bk if r["buckets"] == b and r["mode"] == "0" and "decode_frac" in r]
        add(f"coarse zone map, {b} buckets", 2, rs, np.mean([r["decode_frac"] for r in rs]))
    rs = [r for r in bk if r["buckets"] == "5" and r["mode"] == "4000" and "decode_frac" in r]
    add("5 buckets + merge 256 KB", 2, rs, np.mean([r["decode_frac"] for r in rs]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    nudge = {"merge 256 KB (new default)": (-6, 6), "merge 1 MB": (6, 4), "whole object": (-8, -3),
             "coarse zone map, 3 buckets": (-8, 11), ("coarse zone map, 5 buckets", 1): (-6, 7),
             ("5 buckets + merge 256 KB", 0): (-6, 7), ("5 buckets + merge 256 KB", 1): (-6, -13)}
    for lab, fam, mb, dec, f1v, _ in pts:
        for i, (ax, y) in enumerate(((axes[0], f1v), (axes[1], 100 * dec))):
            ax.scatter(mb, y, color=C[fam], s=42, zorder=3)
            if ax is axes[1] and fam < 2:
                continue  # all at the same share; labelled once below
            dx, dy = nudge.get((lab, i), nudge.get(lab, (6, 3)))
            ax.annotate(lab, (mb, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK2,
                        ha="right" if dx < 0 else "left", va="center" if dx < 0 else "baseline")
    axes[1].annotate("merge settings and whole object:\nmerging changes which bytes are read,\nnot which blocks are decoded",
                     (4.2, 100 * dec0), xytext=(0, 12), textcoords="offset points", fontsize=7.5, color=INK2)
    null = float(np.mean([p[5] for p in pts if p[4] > 0]))
    axes[0].axhline(null, color=MUTED, ls=":", lw=1)
    axes[0].annotate("null (truth 12 days later)", (3, null), xytext=(0, 4), textcoords="offset points",
                     fontsize=8, color=MUTED)
    axes[0].set_ylabel("F1, hottest 5% of blocks")
    axes[0].set_title("What the store learns", loc="left")
    axes[1].set_ylabel("blocks the client decodes (%)")
    axes[1].set_ylim(0, 90)
    axes[1].set_title("What the client still saves", loc="left")
    for ax in axes:
        ax.set_xlabel("payload MB read per query (whole file 23.1 MB)")
        ax.set_xscale("log")
        ax.set_xticks([4, 6, 10, 15, 23.1])
        ax.set_xticklabels(["4", "6", "10", "15", "23.1"])
        ax.minorticks_off()
    fig.suptitle("Bytes the store can see leak; decoding the client skips does not",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_summary.png", dpi=160, bbox_inches="tight")
    print("wrote fig_summary.png")


if __name__ == "__main__":
    if os.path.exists(f"{R}/merge_gaps_t2m_07.jsonl"):
        fig_queries()
    if os.path.exists(f"{R}/defense_t2m_07.jsonl"):
        fig_tradeoff()
    if os.path.exists(f"{R}/bucket_t2m_07.jsonl"):
        fig_summary()
