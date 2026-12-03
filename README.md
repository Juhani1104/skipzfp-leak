# skipzfp-leak

**SkipZFP payload reads can reveal information about a field even when its contents are encrypted.**

[SkipZFP](https://github.com/Juhani1104/SkipZFP) answers queries such as *count(x > T)*
on compressed arrays in cloud storage by reading only the blocks that might match. If
the data and its block bounds are encrypted, the storage provider still sees which
byte ranges each query reads. This repository measures how much of the data that
reveals, with SkipZFP's real code, what it costs to hide it, and whether encrypted
Parquet leaks the same way.

<p align="center">
  <img src="docs/fig_maps.png" width="900"
       alt="Temperature anomaly over Europe on 17 July 2023: the reference, the estimate
            with merge_gap_blocks=0 (almost identical, correlation 0.96, warm area over
            eastern Europe), and the rebuild when reads are merged within 256 KB, the new
            default (visible stripes)">
</p>

<sub>Temperature anomaly over Europe on 17 July 2023, the day with the largest mean anomaly
against July 2022. The middle map is estimated from local storage traces of 100
threshold queries and correlates 0.96 with the reference on this day.</sub>

- **Store traces expose temperature anomalies.** With SkipZFP's old default,
  `merge_gap_blocks=0`, the byte ranges of 100 queries support an estimate of July
  temperature at 4×4×4 block-mean resolution. The estimate has 1.1 K RMSE (last
  year's climatology: 2.8 K) and finds the top 5% of blocks by anomaly with F1 0.72
  (time-shifted null 0.07), without using the query thresholds.
- **Merging reads within 256 KB hides most of it, and is faster.** SkipZFP's paper uses
  this setting, and SkipZFP has made it the default
  ([PR #14](https://github.com/Juhani1104/SkipZFP/pull/14)); in SkipZFP's cloud runs,
  queries at 0.1% selectivity take 49× (temperature) and 27× (wind speed) as long with
  `merge_gap_blocks=0`. The strongest attack found here still finds the hottest 5% with
  F1 0.16 (null 0.04).
- **Payload totals reveal threshold information in the model.** With 256 KB merging,
  the simulated per-query payload byte and request totals give a median threshold error
  of about 1.0 K (null 4.4 K). A fixed full scan makes those two simulated totals constant.

## Installation

Requires [SkipZFP](https://github.com/Juhani1104/SkipZFP), which needs
[libzfp](https://github.com/LLNL/zfp) 1.0 and a C compiler (see its README), and
Python 3.11 or newer.

```bash
git clone https://github.com/Juhani1104/SkipZFP.git
git -C SkipZFP checkout 9d1913b
python -m pip install -e SkipZFP
git clone https://github.com/Juhani1104/skipzfp-leak.git
cd skipzfp-leak
pip install scipy matplotlib xarray dask gcsfs
pip install pyarrow duckdb   # only for the Parquet experiments
```

## Fixed-read defense demo

```bash
python fixed_read_demo.py
python fixed_read_demo.py --json
```

The demo writes a small synthetic SkipZFP store locally. It needs SkipZFP and its
dependencies from Installation. No ERA5 data or cloud credentials are required.
The manifest is sorted once for the immutable store. Each query reads each
manifest object in full and in order into trusted client memory. SkipZFP runs its
usual query against that copy, including selective block decoding.

The demo checks six thresholds. For each one, the normal reader and the fixed-read
reader must match a full scan of the decoded values and decode the same number of
blocks. The fixed-read path must repeat the complete sequence of GET keys, byte
ranges and response lengths, including metadata. The output reports payload GETs,
payload bytes and decoded blocks. JSON also includes the full fixed sequence.
The cost is a whole-store transfer and enough client memory for a compressed copy
per query. Client responses and network timing are outside this check.

## Quick start

```bash
python fetch_july.py data                                # July 2022 and 2023 from ARCO-ERA5, 94 MB each
python capture.py captured --gaps 0,4000 --n 5      # writes stores/t2m_120 with SkipZFP's codec
```

`capture.py` writes the month with SkipZFP's codec in the paper's configuration and logs
every range request of 5 real queries per merge gap. The attack then needs only the
reads:

```python
import numpy as np
from leak import Field, attack, observe, scores
from plan import Planner

a = np.load("data/target_2023_07.npy")[:704]  # July 2023, 704 hours
f = Field(a, np.load("data/aux_2022_07.npy"), 704)  # last July: the attacker's reference
p = Planner("stores/t2m_120")
T = np.quantile(a, np.random.default_rng(0).uniform(0.02, 0.98, 100))  # 100 thresholds

for gap in (0, 4000):  # adjacent blocks only, and merging within 256 KB
    # the blocks each query x > T reads, as the store sees them
    R = np.stack([observe(p.reads(*p.gt(t), gap), p.block_coords(), 16, f.truth.shape) for t in T])
    s = scores(attack(R, f)[0], f)  # the attack never sees T
    print(gap, {k: round(v, 2) for k, v in s.items()})
# 0 {'rmse': 1.01, 'acc': 0.95, 'hot_f1': 0.76}
# 4000 {'rmse': 5.37, 'acc': 0.26, 'hot_f1': 0.08}
```

`Planner` runs SkipZFP's own C planner and merge on the store's zone map and returns
the byte ranges a real query requests. `observe` turns them back into block positions,
as anyone who knows the public format can, and `attack` rebuilds the field from those
read sets alone. This is one seed; the tables below average three.

## How it works

**Threat model.** An honest-but-curious object store, such as a cloud bucket. The
payload and the zone map are encrypted, but object names and sizes are not, and the
store sees every range request. It knows the public SkipZFP format and has last year's
field of the same kind (public reanalysis data), but not this year's, and not the
thresholds. The SkipZFP experiments use local storage traces under this observation
model. The Parquet section tests encrypted files. A weaker model assumes the
observer receives per-query payload byte and request totals.

1. **Record.** For a threshold query x > T, SkipZFP reads exactly the blocks whose
   stored range contains T (the MAYBE blocks), merged into range requests. The store
   turns each request back into blocks.
2. **Order the queries.** Two queries with close thresholds read overlapping sets of
   blocks, so spectral seriation on the overlap recovers the order of the thresholds.
3. **Place each block.** A block's value is near the thresholds of the queries that read
   it, so its average position in the order ranks it. Ranks become temperatures through
   last year's distribution; unread blocks take their nearest read neighbour.
4. **Boundary attack.** Merging fills the gaps between MAYBE blocks, but a merged read
   still starts and ends at a MAYBE block. This attack places only those first and last
   blocks and spreads their anomalies by Gaussian smoothing (σ = 2 blocks).
5. **Read count.** When read sets are nested, as for aggregates and Parquet row groups,
   the number of queries that read a block ranks its maximum directly.

Scores are on 4×4×4 block means: RMSE, anomaly correlation (ACC) against last year's
climatology, and F1 of finding the hottest 5% of blocks by anomaly. Every leakage
number is also scored against the truth 12 days later as a null.

### Checks against the real system

| Check | Compares | Result |
|---|---|---|
| `plan.py` | planner against the range requests of real `query_gt` calls (`capture.py`), 20 queries at 4 merge gaps | same bytes, about 119,000 ranges |
| `verify.py real` | the same on the July store and both summer stores, `merge_gap_blocks=0` and 256 KB, 18 queries | same ranges; bytes and requests equal SkipZFP's `QueryResult` |
| `verify.py coords` | the map from byte offset to block position | every block whose values straddle T is in the read set |
| `verify.py bucket` | the coarse zone map (see Defenses) in a copy of the store, through SkipZFP's unchanged reader | same counts |
| `verify.py control` | the summer attack on shuffled block positions | F1 0.77 drops to 0.03 (null 0.02) |
| `agg.py validate` | planner against real `aggregate_gt` calls, 20 queries | same 84,427 ranges |

`verify.py` and `agg.py validate` were last run with SkipZFP's code as of `9d1913b`.
Every script passes its merge gap explicitly, so SkipZFP's change of default does not
change any result here.

## Results

July 2023 2 m temperature over Europe (128×256 at 0.25°, 704 hours), the paper's layout,
100 queries with thresholds drawn uniformly between the 2nd and 98th percentile, mean of
3 seeds, unless noted.

| Experiment | Headline |
|---|---|
| Merge gaps | F1 0.72 with adjacent blocks only, 0.16 at 256 KB (nulls 0.07 and 0.04) |
| Other fields | January temperature, wind speed and precipitation all leak with adjacent blocks only (F1 0.71–0.85); at 256 KB only January keeps some (0.24, null 0.13) |
| Aggregate queries | F1 0.51 with adjacent blocks only, 0.06 at 256 KB |
| Fixed alert levels | the read set of x > 30 °C is the alert area (F1 0.92, random 0.07) |
| A summer as 544 tiles | x > 38 °C reads 93 tiles, 91 of which reach 38 °C |
| Encrypted Parquet | given a byte-range to row-group map, the hottest 5% of row groups with F1 0.84 (null 0.15) |
| Simulated payload totals | threshold error about 1.0 K at 256 KB (null 4.4 K) |
| Padding the sizes | a ladder ×2 gives 2.2–3.1 K median error; the fixed-scan simulation gives the same totals for all queries |
| Coarse zone map | 5 buckets with 256 KB merging come within 0.02 of the null, at 3.5–4.2× the decoding |
| Dummy reads, batching | F1 0.22 with 20% dummy reads, 0.19 with batches of 16 |

### Merge gaps

| Reads merged within | MB per query | Requests per query | RMSE (K) | ACC | Hottest-5% F1, ordering | Hottest-5% F1, boundary |
|---|---|---|---|---|---|---|
| adjacent blocks only (`merge_gap_blocks=0`, old default) | 4.1 | 29,126 | 1.10 | 0.94 | 0.72 | 0.62 |
| 1 KB | 10.9 | 1,005 | 3.29 | 0.55 | 0.23 | 0.31 |
| 16 KB | 14.5 | 123 | 3.87 | 0.47 | 0.20 | 0.27 |
| 64 KB | 16.9 | 41 | 4.42 | 0.39 | 0.18 | – |
| 256 KB (SkipZFP paper, new default) | 20.2 | 12 | 5.45 | 0.25 | 0.07 | 0.16 |
| 1 MB | 20.8 | 11 | 4.74 | 0.28 | 0.05 | 0.16 |
| whole objects (a full scan here) | 23.1 | 11 | 2.83 (climatology) | – | – | – |

The nulls are 0.03–0.07 for both attacks, and the null ACC is about 0.12 at
`merge_gap_blocks=0` and 0.16 at 1 MB. At every merge gap measured from 1 KB up, the
boundary attack beats the ordering attack: at 256 KB only 0.2% of the blocks are first or last blocks of a read,
yet they lift F1 from 0.07 to 0.16. Merging within 256 KB leaves little beyond geography
and the daily cycle, but not nothing.

<p align="center">
  <img src="docs/fig_queries.png" width="900"
       alt="RMSE and hottest-5% F1 against number of queries: with merge_gap_blocks=0 the
            error falls below climatology after a handful of queries and F1 reaches 0.75;
            with merging within 256 KB or 1 MB both stay at the level of no information">
</p>

Five queries already give F1 0.38, and the attack saturates around 50. Knowing the
thresholds barely helps (RMSE 1.06 K with them, 1.10 K without; F1 0.68 and 0.72).
Without last year's data the store can still rank the blocks, and one physical fact,
that Europe is warmer to the south, tells it which end is warm: the signed Spearman
correlation with the truth is 0.995 in July and in January, in all 3 seeds. Two-sided
range queries leak as much as one-sided ones.

**What merging costs in the cloud.** In SkipZFP's own measurements on ten years of ERA5
in Google Cloud Storage (`experiments/results/ablation.jsonl` there, 20 repetitions each,
0.1% selectivity, the only selectivity measured with `merge_gap_blocks=0`), the median
temperature query took 16.3 s with `merge_gap_blocks=0` (71,381 requests), 0.47 s
merging within 64 KB, 0.33 s within 256 KB, 0.35 s within 850 KB, and 1.56 s for a full
scan; for wind speed 14.8 s, 0.84 s, 0.56 s, 0.48 s and 1.45 s. Requests, not bytes,
dominate, so the merging that hides most of the field is also among the fastest
settings.

### Defenses

Each defense against its best attack, 100 queries, mean of 2 seeds; the merge gaps
against the boundary attack, 3 seeds.

| Defense | MB per query | Requests | Hottest-5% F1 | Best attack |
|---|---|---|---|---|
| none | 4.1 | 29,013 | 0.73 | ordering |
| random dummy reads, 1% of blocks | 4.3 | 31,359 | 0.68 | drop isolated reads, then ordering |
| random dummy reads, 20% | 7.5 | 63,487 | 0.22 | drop isolated reads, then ordering |
| batches of 16 queries (store sees only the union) | – | – | 0.19 | read frequency: rarely read blocks are extreme |
| whole 64×16×32 sub-chunk | 17.0 | 63 | 0.20 | ordering |
| merge within 256 KB | 20.1 | 12 | 0.16 | boundary |
| full scan of all objects | 23.1 | 11 | – | constant payload read set |

<p align="center">
  <img src="docs/fig_tradeoff.png" width="900"
       alt="Hottest-5% F1 against MB and requests per query for defenses with matching leak and cost records">
</p>

In `results/defense_t2m_07.jsonl` the batch rows' `mb_per_query` and `requests_per_query`
are the costs of each query read on its own, not of the union the store sees, so the
table and figure leave them out. `defense.py` scores and costs a batch on the union of
its queries and divides the cost by the number of queries; a budget of 100 queries gives
six complete batches of 16, or 96 queries.

**Coarse zone map.** The writer can round every block's bounds outward to one public grid
of B buckets (`bucket.py`). The format works with the existing SkipZFP reader. The
ideal grid gives the same classification within each bucket. The C planner applies
a floating-point margin to its bounds, and the experiment samples 20 pairs of
interior thresholds. The F1 and entropy results describe the experiment. More blocks
can become MAYBE, increasing decoding. The table reports the better of the
ordering and boundary methods, with 3 seeds for the 256 KB results.

| Zone map | Blocks decoded per query | Hottest-5% F1, adjacent only | at 256 KB, July (null) | at 256 KB, January (null) |
|---|---|---|---|---|
| SkipZFP's (255 steps per unit) | 18% | 0.72 | 0.16 (0.04) | 0.24 (0.13) |
| 51 buckets | 24% | 0.71 | 0.15 (0.05) | 0.24 (0.14) |
| 15 buckets | 37% | 0.66 | 0.11 (0.06) | 0.28 (0.21) |
| 5 buckets | 62% | 0.42 | 0.08 (0.06) | 0.25 (0.23) |
| 3 buckets | 82% | 0.03 | 0.01 (0.01) | 0.22 (0.19) |

Five buckets together with 256 KB merging bring both months to within 0.02 of their
nulls, at 3.5× (July) and 4.2× (January) the blocks decoded, while the bytes read barely
change (21.9 against 20.2 MB per query in July). The separate five-bucket experiment
with `merge_gap_blocks=0` reports F1 0.31 (null 0.03).

<p align="center">
  <img src="docs/fig_summary.png" width="900"
       alt="Left: hottest-5% F1 against MB read per query for SkipZFP's merge gaps, whole
            objects, the coarse zone map without merging, and 5 buckets with 256 KB merging,
            which lands near the null. Right: the share of blocks the client decodes, which
            merging does not change and coarser zone maps raise">
</p>

### Response sizes and padding

The weaker observer is assumed to know the payload bytes and request count for
each query. `volume.py` obtains these totals from SkipZFP's plans. It uses last year's
field for calibration. This experiment assumes that measurements are grouped by
query and does not measure TLS packet sizes, timing, or connection reuse.

`pad.py` models geometric ladders by rounding the two payload totals separately.
The number of distinct pairs observed in each sample is descriptive. Calibration
counts do not bound the number of outcomes on a new field or workload. Median absolute
threshold error over 100 queries, mean of three seeds:

| Reads | Padding | Calibration pairs | Median error (K) | MB per query | Requests per query |
|---|---|---|---|---|---|
| July, adjacent blocks only | none | 400 | 0.62 | 4.1 | 29,126 |
| July, merged within 256 KB | none | 335 | 1.04 | 20.2 | 12 |
| | ladder ×1.25 | 11 | 2.69 | 21.8 | 14 |
| | ladder ×2 | 4 | 3.12 | 22.2 | 17 |
| Summer as 544 tiles, merged within 256 KB | none | 399 | 1.06 | 48.4 | 459 |
| | ladder ×1.25 | 22 | 1.13 | 55.5 | 511 |
| | ladder ×2 | 7 | 2.24 | 61.9 | 631 |
| Summer as 544 tiles, whole objects | none | 151 | 2.21 | 60.2 | 459 |
| | ladder ×2 | 3 | 2.63 | 67.8 | 631 |

`pad.py`'s `constant` scheme reads every object once per query, so both totals are the
same for every threshold: 23.1 MB and 11 requests for July, and 71.3 MB and 544 requests
for the summer tiles. The `constant` rows in `results/pad.jsonl` follow a different rule:
bytes padded to the whole array, and requests to the largest count any threshold needs on
last year's field. Some of this year's queries need more requests, so those rows do not
have a constant size, and the table leaves them out.

### More experiments

<details>
<summary>Other months and variables</summary>

January 2023 2 m temperature, July 2023 10 m wind speed and July 2023 precipitation (wet
tail: thresholds between the 80th and 99.9th percentile), 100 queries, 2 seeds.

| Field | Merging | MB per query | Requests | ACC (null) | Hottest-5% F1 (null) |
|---|---|---|---|---|---|
| January temperature | adjacent only | 3.0 | 13,216 | 0.94 (−0.03) | 0.85 (0.11) |
| | 1 KB | 7.3 | 1,038 | 0.80 | 0.50 |
| | 16 KB | 11.0 | 148 | 0.68 | 0.35 |
| | 256 KB | 20.3 | 12 | 0.14 (0.07) | 0.24 (0.13) |
| July wind speed | adjacent only | 7.4 | 32,651 | 0.96 (0.08) | 0.76 (0.09) |
| | 1 KB | 16.4 | 1,069 | 0.60 | 0.31 |
| | 256 KB | 22.9 | 11 | 0.01 (0.09) | 0.00 (0.04) |
| July precipitation | adjacent only | 7.4 | 31,664 | 0.84 | 0.71 (wettest 5%) |
| | 1 KB | 16.9 | 1,143 | 0.33 | 0.14 |
| | 256 KB | 22.9 | 11 | −0.02 | 0.01 |

Merging within 256 KB removes the leak for wind and precipitation, where almost every
block falls inside the merged reads (99%), but leaves some in January temperature. At
256 KB the boundary attack stays at F1 0.05 or below for these three fields. Scores
below the null mean no information: with nearly identical read sets the rebuild
degenerates.

</details>

<details>
<summary>Aggregate queries</summary>

SUM and AVG of x > T also need the values of the IN blocks, so they read every block
whose stored maximum is above T: 13.2 MB per query at `merge_gap_blocks=0`, against
4.1 MB for a count. These read sets are nested, so the read-count attack needs no
ordering, and it scores the same as the ordering attack. Aggregates leak less than
counts: hottest-5% F1 0.51 at `merge_gap_blocks=0` and 0.06 at 256 KB.

</details>

<details>
<summary>Fixed alert levels</summary>

A heat-monitoring client more likely asks the same public alert levels every time.
Asking x > 30 °C again and again shows the store a single read set, and at
`merge_gap_blocks=0` that read set is the alert area: F1 0.92 against the blocks whose
maximum exceeds 30 °C, where a random guess of the same size scores 0.07. With three
levels (25, 30 and 35 °C), the 35 °C area comes out with F1 0.95 (random 0.01). At
256 KB the same areas score 0.26 and 0.09 (random 0.12 and 0.03), and whole-object reads
score the random guess. A few fixed levels reveal the alert areas but not the rest of the
field (hottest-5% F1 0.005, null 0.006). One run each, since the thresholds are fixed.

</details>

<details>
<summary>Many objects</summary>

One month is only 11 objects, and every query reads all of them. A whole summer (June to
August 2023, 2176 hours, 71.3 MB) makes 34 objects of 64 hours with the paper's object
shape, or 544 when space is also cut into 16 tiles (64×32×64), as Zarr datasets often
are. A query can now skip whole objects, which saves I/O and shows which objects hold a
value above T.

- **Tiles show where it is hot.** x > 38 °C reads 93 tiles, 91 of which reach 38 °C
  (F1 0.99), and x > 30 °C and x > 35 °C read exactly the 264 and 156 tiles that reach
  them. This holds for every read mode, since a skipped tile is never read; with whole
  objects the alert queries read 22.4 MB of the 71.3 MB. With 100 thresholds in the hot
  tail (98th to 99.999th percentile), counting reads per tile finds the 27 hottest tiles
  with F1 0.67 (null 0.26; 0.35–0.97 across 3 seeds).
- **Time slabs show little.** 31 of the 34 slabs reach 38 °C and all of them reach
  35 °C, and the tail queries find the 5 hottest slabs no better than the null (F1 0.24,
  null 0.25).

Inside the objects, merging within 256 KB leaks more with tiles than with slabs: with
100 random thresholds the hottest-5% F1 is 0.16 (null 0.05) against 0.07 (null 0.03).
The object-level F1 values are averages over 500 random tie-breaks (`verify.py ties`),
because many objects are read by the same number of queries.

</details>

<details>
<summary>Encrypted Parquet</summary>

Parquet keeps a minimum and maximum per row group, and readers skip row groups by them.
With Parquet modular encryption these statistics are encrypted, but the reads are not
hidden. The same July field was written as 704 row groups of 32,768 rows in two orders:
by hour (one row group per hour), or by 16×32 tile and then hour (one row group per
tile and 64 hours, like SkipZFP's objects). A client with the key ran `count(x > T)`
through `pyarrow.dataset`, and through DuckDB's own Parquet encryption and reader over
HTTP against a server that logs every range request. With the experiment's byte-range
to row-group map, the observed reads corresponded to the groups whose maximum
exceeded T in every measured query.

For PyArrow the experimenter obtained the map from decrypted footer metadata.
For DuckDB the experimenter built it using calibration queries with the key.
The following ranking results assume that map is already known. They use 100 heat
queries (98th to 99.999th percentile), three seeds, and no knowledge of their thresholds:

| Row order | Spearman ρ with the true maximum (null) | Hottest-5% F1 (null) | MB per query, pyarrow / DuckDB | Requests per query, pyarrow / DuckDB |
|---|---|---|---|---|
| hour | 0.99 (0.33) | 0.30 (0.08) | 39.9 / 52.3 (files 66.3 / 88.0 MB) | 29 / 415 |
| tile, then hour | 0.85 (0.74) | 0.84 (0.15) | 20.5 / 22.7 (files 71.7 / 83.1 MB) | 32 / 179 |

F1 is the average over 500 random tie-breaks. Thresholds across the whole range (2nd to
98th percentile) read almost every row group (99.5% by hour, 81% by tile) and find the
hottest row groups no better than the null (pyarrow, 2 seeds).

</details>

## Recommendations

- Merge reads within about 256 KB, SkipZFP's default since
  [PR #14](https://github.com/Juhani1104/SkipZFP/pull/14): left at `None`,
  `merge_gap_blocks` allows 256 KB of unneeded bytes at the rate being read, which is
  4000 blocks at the paper's 8 bits per value. Do not set `merge_gap_blocks=0` when the
  store is not trusted.
- If thresholds are sensitive, account for both bytes and request counts. Reading
  the same public set of objects and ranges for every query fixes those payload
  observations. Timing and other traffic require separate evaluation.
- With 256 KB merging and five buckets, July's measured F1 was 0.08 (null 0.06)
  and January's was 0.25 (null 0.23), at about 4× the decoding. These results
  quantify the tested workload. Reading whole objects can still reveal which
  objects were selected.
- Do not rely on random dummy reads: real read sets are connected, dummy ones are not.
  Batching queries still shows how often each block is read.
- For encrypted Parquet, selective I/O can reveal row-group selection when the
  byte-range map is known, especially for tail filters on the tested tiled layout.

## Reproducing

| Level | Command | Needs |
|---|---|---|
| Verify the fixed-read defense | `python fixed_read_demo.py --json` | SkipZFP, NumPy and Zarr |
| Redraw the figures | `python figures.py` and `python maps.py` | the result files; `maps.py` also needs `data/` and `stores/` |
| Run the checks | `VERIFY_SCRATCH=DIR python verify.py all` | `data/`, `stores/` and pyarrow |
| Rerun an experiment | see the table below | `data/` and the stores described below |

`data/` and `stores/` are large and not in the repository; the fetch scripts download
the fields from the public [ARCO-ERA5](https://github.com/google-research/arco-era5)
store. Start with the Quick start to build the July store. Run the other-months and
summer experiments before using checks that open their stores.

`results/` holds the result files behind every number here. Many scripts append, so set
`OUT=$(mktemp -d)` before running the commands below and use a fresh `OUT` per run.
Use separate output paths for repeated configurations that you want to keep apart.

<details>
<summary>Result → script → result file</summary>

| Result | Command | Output |
|---|---|---|
| Fetch July 2022 and 2023 | `python fetch_july.py data` | `data/*_07.npy` |
| Real queries with logged ranges | `python capture.py "$OUT/captured" --gaps 0,16,250,4000 --n 5` | ranges + stats |
| Merge gaps, number of queries, layouts | `python merge_gaps.py "$OUT/merge_gaps_t2m_07.jsonl"` | `$OUT/merge_gaps_t2m_07.jsonl` |
| Defenses | `python defense.py "$OUT/defense_t2m_07.jsonl"` | `$OUT/defense_t2m_07.jsonl` |
| Nulls, frequency attack | `python defense_attacks.py "$OUT/defense_attacks_t2m_07.jsonl"` | `$OUT/defense_attacks_t2m_07.jsonl` |
| No auxiliary data, range queries | `python variants.py "$OUT/variants_t2m_07.jsonl"` | `$OUT/variants_t2m_07.jsonl` |
| Other months and variables | `python fetch_months.py data && sh run_other_fields.sh "$OUT"` | `$OUT/merge_gaps_{t2m_01,ws_07,tp_07}.jsonl` |
| Fetch June to August 2022 and 2023 | `python fetch_summer.py data` | `data/*_t2m_jja.npy` |
| Boundary attack | `python boundary.py "$OUT/boundary_t2m_07.jsonl" --gaps 0,16,250,4000,15625,object`; for `t2m_01`, `ws_07`, `tp_07`: `--var VAR --seeds 2 --gaps 0,4000,15625,object` | `$OUT/boundary_*.jsonl` |
| Coarse zone map | `python bucket.py "$OUT/bucket_VAR.jsonl" --var VAR --seeds 3` | `$OUT/bucket_*.jsonl` |
| Aggregate queries | `python agg.py validate && python agg.py run "$OUT/agg_t2m_07.jsonl"` | `$OUT/agg_t2m_07.jsonl` |
| Fixed alert levels | `python workload.py "$OUT/workload.jsonl"` | `$OUT/workload.jsonl` |
| Response sizes | `python volume.py "$OUT/volume.jsonl"` and `--var t2m_01` | `$OUT/volume.jsonl` |
| Padding the sizes | `python pad.py "$OUT/pad.jsonl"` | `$OUT/pad.jsonl` |
| Orientation without auxiliary data | `python noaux.py "$OUT/noaux.jsonl"` | `$OUT/noaux.jsonl` |
| Many objects | `python summer.py "$OUT/summer.jsonl"` and `python summer.py "$OUT/summer_tiles.jsonl" --chunk 64,32,64` | `$OUT/summer*.jsonl` |
| Encrypted Parquet | `python parquet_leak.py WORK "$OUT/parquet_t2m_07.jsonl" --seeds 3` and `python parquet_duckdb.py WORK "$OUT/parquet_duckdb_t2m_07.jsonl"` | `$OUT/parquet_t2m_07.jsonl`, `$OUT/parquet_duckdb_t2m_07.jsonl` |
| Checks | `VERIFY_SCRATCH=DIR python verify.py all` | printed |
| Figures | `python maps.py && python figures.py` | `docs/*.png` |

</details>

## Repository layout

```
leak.py           what the store sees, the ordering attack, scores
plan.py           SkipZFP's own planner and merge, without reading payloads
capture.py        real queries through a store that logs every range request
fixed_read_demo.py  fixed-read defense and count verification on synthetic data
fetch_*.py        ERA5 downloads from the public ARCO-ERA5 store
merge_gaps.py …   one script per experiment (see Reproducing)
parquet_trace.py  encrypted Parquet with a logging filesystem, used by parquet_leak.py
verify.py         independent checks against the real system
figures.py        figures from the result files; maps.py draws the map figure
results/          raw results, one jsonl per experiment and field
docs/             figures
```

## Limitations

- One region and blocks of 4×4×4 values: one month for most experiments, one summer for
  the many-objects experiment, and one month of one variable, in two row orders, for
  Parquet. The cloud measurements of merging are on ten years of the same region, with
  the same object shape.
- Thresholds are drawn from the field's own distribution, except for the fixed alert
  levels. The frequency attack on batches assumes this distribution.
- The attacks are simple, so the leakage numbers are lower bounds, and the defense
  numbers are only as strong as the attacks tried: ordering, boundary, read count,
  read frequency and dropping isolated reads. The boundary attack's smoothing width was
  chosen among σ = 1, 2 and 4; at 256 KB in July they give F1 0.12, 0.16 and 0.16.
- The volume model uses planner payload totals with query boundaries given. Network
  framing, retries, timing, and concurrent traffic were outside the measurements.
- The padding experiments simulate payload totals. The fixed-read demo measures GET
  traces on an immutable local synthetic store. A deployment would need to account
  for version changes, retries, response sizes and timing.

## Related work

Leakage-abuse attacks on encrypted databases rebuild values from which records range
queries return (Kellaris et al., CCS 2016; Lacharité, Minaud and Paterson, IEEE S&P 2018;
Grubbs et al., CCS 2018). Data skipping over encrypted Parquet is supported in practice
(Ta-Shma et al., "Extensible Data Skipping"), and Felius (VLDB 2024 PhD workshop) points
out that encryption does not stop access-pattern leakage in data lakes. We did not find a
measurement of how much zone-map skipping over encrypted scientific arrays leaks, or of
what hiding it costs.
