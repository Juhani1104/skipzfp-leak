"""What the store sees, and what an attacker can rebuild from it.

usage: from leak import Field, observe, attack, scores

Threat model (honest-but-curious object store): payload and zone map are encrypted,
but objects keep their names and sizes and every query's byte ranges are visible.
The store knows the public SkipZFP format (so it can map a byte offset to a block)
and has auxiliary data of the same kind: last year's field for the same month.
It does not know the thresholds unless an experiment says so.

The attack, per query, marks the blocks covered by its reads. A block is read by a
threshold query x > T roughly when its value range contains T, so ordering queries
by how their read sets overlap recovers the order of their thresholds (spectral
seriation), and each block's position in that order estimates its value. Ranks are
mapped to values with last year's distribution, and blocks never read are filled
from their nearest read neighbour.
"""

import numpy as np
from scipy import ndimage, stats

BLOCK = 4
DAY = 6  # blocks per 24 h along time


class Field:
    """Block-level truth and climatology for one target month."""

    def __init__(self, target: np.ndarray, aux: np.ndarray, nt: int):
        a, b = target[:nt], aux[:nt]
        self.truth = block_mean(a)
        self.ref = block_mean(b)
        # climatology: last year's mean daily cycle, per block
        self.clim = np.stack([self.ref[i % DAY :: DAY].mean(0) for i in range(self.truth.shape[0])])
        self.anom = self.truth - self.clim


def block_mean(a: np.ndarray) -> np.ndarray:
    t, y, x = (s // BLOCK for s in a.shape)
    return a[: t * BLOCK].reshape(t, BLOCK, y, BLOCK, x, BLOCK).mean((1, 3, 5))


def observe(reads: np.ndarray, coords: np.ndarray, t_per_chunk: int, shape: tuple) -> np.ndarray:
    """Blocks covered by a query's reads, from rows (chunk, start_byte, end_byte)."""
    seen = np.zeros(shape, bool)
    if len(reads) == 0:
        return seen
    bs = 64
    starts = reads[:, 1] // bs
    ends = reads[:, 2] // bs
    lens = ends - starts
    pos = np.repeat(starts - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
    chunk = np.repeat(reads[:, 0], lens)
    c = coords[pos]
    seen[chunk * t_per_chunk + c[:, 0], c[:, 1], c[:, 2]] = True
    return seen


def seriate(R: np.ndarray) -> np.ndarray:
    """Spectral ordering of queries from Jaccard overlap of their read sets."""
    A = R.reshape(R.shape[0], -1).astype(np.float32)
    S = A @ A.T
    d = np.diag(S)
    S = S / (d[:, None] + d[None] - S + 1)
    L = np.diag(S.sum(1)) - S
    return np.linalg.eigh(L)[1][:, 1]


def orient(score: np.ndarray, R: np.ndarray, clim: np.ndarray) -> np.ndarray:
    """Flip the ordering so warmer thresholds read warmer climatology."""
    w = R.sum((1, 2, 3))
    warm = (R * clim).sum((1, 2, 3)) / np.maximum(w, 1)
    return -score if np.corrcoef(score, warm)[0, 1] < 0 else score


def estimate(R: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Each block's mean key over the queries that read it; unread blocks take the nearest read one."""
    w = R.sum(0).astype(float)
    e = np.tensordot(key.astype(float), R, axes=1) / np.maximum(w, 1)
    if (w == 0).all():
        return np.zeros(R.shape[1:])
    if (w == 0).any():
        i = ndimage.distance_transform_edt(w == 0, return_distances=False, return_indices=True)
        e = e[tuple(i)]
    return e


def quantile_map(e: np.ndarray, ref: np.ndarray) -> np.ndarray:
    r = stats.rankdata(e).reshape(e.shape) / e.size
    return np.quantile(ref, r.ravel()).reshape(e.shape)


def attack(R: np.ndarray, f: Field, thresholds: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Rebuilt field and Kendall tau of the recovered query order.

    With thresholds=None the attacker only sees read sets. With thresholds given
    (known-threshold model) it uses them directly instead of a recovered order.
    """
    if thresholds is not None:
        return estimate(R, thresholds), 1.0
    s = orient(seriate(R), R, f.clim)
    rank = np.empty(len(s))
    rank[np.argsort(s)] = np.arange(len(s))
    return quantile_map(estimate(R, rank), f.ref), float("nan")


def hot_f1(est_anom: np.ndarray, anom: np.ndarray, q: float = 0.95) -> float:
    """F1 of finding the hottest 5% of blocks (by anomaly) from the estimate's hottest 5%."""
    t = anom > np.quantile(anom, q)
    p = est_anom > np.quantile(est_anom, q)
    tp = (t & p).sum()
    return float(2 * tp / (t.sum() + p.sum()))


def scores(est: np.ndarray, f: Field) -> dict:
    an = est - f.clim
    return dict(
        rmse=float(np.sqrt(np.mean((est - f.truth) ** 2))),
        acc=float(np.corrcoef(an.ravel(), f.anom.ravel())[0, 1]),
        hot_f1=hot_f1(an, f.anom),
    )
