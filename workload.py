"""Realistic workloads: a few fixed, public thresholds asked again and again.

usage: python workload.py OUT.jsonl [--var t2m]

The earlier experiments drew 100 random thresholds. A real heat-monitoring client
more likely asks the same alert levels every time, and those levels are often
public. Workloads (July 2 m temperature):

  alert30     x > 30 C only
  alerts      x > 25 C, x > 30 C, x > 35 C
  pct         x > last year's 90th, 95th and 99th percentile
  random      100 random thresholds, as before (reference)

Asking the same threshold again reads the same ranges, so a workload of k
distinct thresholds shows the store at most k read sets. With the thresholds
known, the attacker reads them directly:
- alert region: blocks inside the reads of x > T are blocks whose value range
  holds T, so for the highest level T_top the read set itself says where the
  alert fires. Scored as F1 against the blocks whose true max exceeds T_top, and,
  for whole-object reads, the objects (64 h periods) whose true max exceeds T_top.
- hottest 5%: leak.attack with the known thresholds, as in the earlier runs.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary import object_reads  # noqa: E402
from extra import null_scores  # noqa: E402
from leak import BLOCK, Field, attack, observe, scores  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
K = 273.15


def f1(pred: np.ndarray, truth: np.ndarray) -> float:
    s = pred.sum() + truth.sum()
    return float(2 * (pred & truth).sum() / s) if s else float("nan")


def block_max(a: np.ndarray) -> np.ndarray:
    t, y, x = (s // BLOCK for s in a.shape)
    return a[: t * BLOCK].reshape(t, BLOCK, y, BLOCK, x, BLOCK).max((1, 3, 5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    args = ap.parse_args()
    a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")
    aux = np.load(f"{HERE}/data/aux_2022_07.npy").astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, aux, nt)
    p = Planner(f"{HERE}/stores/t2m_120")
    coords = p.block_coords()
    chunk_bytes = len(coords) * p.block_size
    bmax = block_max(a)
    omax = a.reshape(-1, 64, *a.shape[1:]).max((1, 2, 3))
    workloads = {
        "alert30": [K + 30],
        "alerts": [K + 25, K + 30, K + 35],
        "pct": list(np.quantile(aux, [0.90, 0.95, 0.99])),
        "random": list(np.quantile(a, np.random.default_rng(0).uniform(0.02, 0.98, 100))),
    }
    out = open(args.out, "a")
    for name, T in workloads.items():
        T = np.array(T, float)
        for mode in ("0", "4000", "object"):
            R = np.zeros((len(T), *f.truth.shape), bool)
            objs, nbytes = [], []
            for i, t in enumerate(T):
                rd = p.reads(*p.gt(float(t)), 0 if mode in ("0", "object") else int(mode))
                if mode == "object":
                    rd = object_reads(rd, chunk_bytes)
                R[i] = observe(rd, coords, 16, f.truth.shape)
                objs.append(np.isin(np.arange(len(omax)), rd[:, 0]))
                nbytes.append(int((rd[:, 2] - rd[:, 1]).sum()))
            top = int(np.argmax(T))
            truth_b = bmax > T[top]
            truth_o = omax > T[top]
            # a random guess of the same size, for scale
            rnd = np.zeros(truth_b.size, bool)
            rnd[np.random.default_rng(1).choice(truth_b.size, int(R[top].sum()), replace=False)] = True
            est = attack(R, f, thresholds=T)[0] if R.any() else f.clim
            row = dict(workload=name, mode=mode, thresholds=len(T), t_top_c=float(T[top] - K),
                       mb_per_query=float(np.mean(nbytes) / 1e6),
                       alert_blocks_true=int(truth_b.sum()), alert_block_f1=f1(R[top], truth_b),
                       alert_block_f1_random=f1(rnd.reshape(truth_b.shape), truth_b),
                       alert_objects_true=int(truth_o.sum()), objects_read=int(objs[top].sum()), objects=len(omax),
                       alert_object_f1=f1(objs[top], truth_o), **scores(est, f), **null_scores(est, f))
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{name} mode {mode}: top {row['t_top_c']:.1f} C, {row['mb_per_query']:.1f} MB; alert blocks "
                  f"{row['alert_blocks_true']} f1 {row['alert_block_f1']:.2f} (random {row['alert_block_f1_random']:.2f}); "
                  f"alert objects {row['alert_objects_true']}/{len(omax)} read {row['objects_read']} f1 "
                  f"{row['alert_object_f1']:.2f}; hot5% f1 {row['hot_f1']:.2f} (null {row['hot_f1_null']:.2f})",
                  flush=True)


if __name__ == "__main__":
    main()
