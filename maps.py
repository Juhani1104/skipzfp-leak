"""Map figure: what the store rebuilds for one day, with and without merged reads.

usage: python maps.py

Runs the attack on 100 queries (seed 0, layout 120) at merge gap 0 (SkipZFP's
old default) and 4000 blocks (256 KB, the paper's setting and the new default), and draws the true
temperature anomaly against last year's climatology next to both rebuilt
anomalies, for the hottest day of the month in the target data.
Writes docs/fig_maps.png and results2/maps.npz.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leak import Field, attack, observe, scores  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK2, SURF = "#52514e", "#fcfcfb"

a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")[:704]
f = Field(a, np.load(f"{HERE}/data/aux_2022_07.npy").astype("float32"), 704)
p = Planner(f"{HERE}/stores/t2m_120")
coords = p.block_coords()
rng = np.random.default_rng(0)
T = np.quantile(a, rng.uniform(0.02, 0.98, 100))
est = {}
for gap in (0, 4000):
    R = np.stack([observe(p.reads(*p.gt(float(t)), gap), coords, 16, f.truth.shape) for t in T])
    est[gap] = attack(R, f)[0]
    print(gap, scores(est[gap], f), flush=True)

# hottest day: the 6 time blocks (24 h) with the largest mean anomaly
day = int(np.argmax([f.anom[d * 6:(d + 1) * 6].mean() for d in range(f.anom.shape[0] // 6)]))
sl = slice(day * 6, (day + 1) * 6)
panels = [("truth", f.anom[sl].mean(0)),
          ("store's rebuild: adjacent blocks only (old default)", (est[0] - f.clim)[sl].mean(0)),
          ("store's rebuild: merging within 256 KB (new default)", (est[4000] - f.clim)[sl].mean(0))]
np.savez(f"{HERE}/results2/maps.npz", day=day, **{f"p{i}": v for i, (_, v) in enumerate(panels)})
v = float(np.quantile(np.abs(panels[0][1]), 0.99))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), facecolor=SURF, layout="constrained")
for ax, (title, img) in zip(axes, panels):
    im = ax.imshow(img, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
cb = fig.colorbar(im, ax=axes, shrink=0.8)
cb.set_label("anomaly vs last July (K)", color=INK2)
fig.suptitle(f"Temperature anomaly against July 2022, Europe, {day + 1} July 2023, rebuilt from 100 encrypted queries",
             x=0.01, ha="left", fontweight="bold")
fig.savefig(f"{HERE}/docs/fig_maps.png", dpi=160, bbox_inches="tight")
print("wrote docs/fig_maps.png, day", day + 1)
