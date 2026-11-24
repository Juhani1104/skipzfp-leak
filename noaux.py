"""Attack with no auxiliary data: orient the ranking with one physical fact.

usage: python noaux.py OUT.jsonl [--seeds 3]

variants.py showed that without last year's field the store can still rank the
blocks (Spearman |rho| 0.995 at 100 queries, no merging), but not tell the warm
end from the cold end, so it scored the better direction as an upper bound.
Here the store picks the direction itself from a fact it can know without any
data: over Europe it is warmer to the south. ERA5 stores latitude from north to
south, so a higher row index should read warmer; the ranking is flipped when its
row means fall with the row index. Scores are signed: a wrong flip shows up as a
negative rho, not hidden by taking the better direction.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leak import Field, estimate, observe, seriate  # noqa: E402
from plan import Planner  # noqa: E402
from variants import top_f1  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = {"t2m_07": ("target_2023_07", "aux_2022_07", "t2m_120"),
          "t2m_01": ("target_t2m_01", "aux_t2m_01", "t2m_01_120")}


def south_is_warm(e: np.ndarray) -> np.ndarray:
    """Flip e (t, y, x) if its row means do not rise from north (row 0) to south."""
    rows = e.mean((0, 2))
    return e if np.corrcoef(rows, np.arange(len(rows)))[0, 1] >= 0 else -e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    out = open(args.out, "a")
    for name, (tgt, aux, store) in FIELDS.items():
        a = np.load(f"{HERE}/data/{tgt}.npy").astype("float32")
        nt = a.shape[0] // 64 * 64
        a = a[:nt]
        f = Field(a, np.load(f"{HERE}/data/{aux}.npy").astype("float32"), nt)
        # check the grid assumption on the truth (not used by the attack)
        truth_rows = np.corrcoef(f.truth.mean((0, 2)), np.arange(f.truth.shape[1]))[0, 1]
        p = Planner(f"{HERE}/stores/{store}")
        coords = p.block_coords()
        for gap in (0, 16, 250, 4000):
            for seed in range(args.seeds):
                rng = np.random.default_rng(seed)
                T = np.quantile(a, rng.uniform(0.02, 0.98, 100))
                R = np.stack([observe(p.reads(*p.gt(float(t)), gap), coords, 16, f.truth.shape) for t in T])
                for n in (20, 100):
                    s = seriate(R[:n])
                    rank = np.empty(n)
                    rank[np.argsort(s)] = np.arange(n)
                    e = south_is_warm(estimate(R[:n], rank))
                    rho = float(stats.spearmanr(e.ravel(), f.truth.ravel())[0])
                    row = dict(field=name, gap=gap, seed=seed, queries=n, rho=rho, top_f1=top_f1(e, f.truth),
                               truth_row_corr=float(truth_rows))
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(f"{name} gap {gap} seed {seed} n {n}: rho {rho:+.3f} top5% f1 {row['top_f1']:.2f} "
                          f"(truth rows vs index {truth_rows:+.2f})", flush=True)


if __name__ == "__main__":
    main()
