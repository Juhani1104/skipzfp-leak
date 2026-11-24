# skipzfp-leak

**Encrypting a SkipZFP array does not hide it: which bytes each query reads gives the data away.**

[SkipZFP](https://github.com/Juhani1104/SkipZFP) answers queries such as *count(x > T)*
on compressed arrays in cloud storage by reading only the blocks that might match. If
the data and its block bounds are encrypted, the storage provider still sees which
byte ranges each query reads. This repository measures how much of the data that
reveals, with SkipZFP's real code, what it costs to hide it, and whether encrypted
Parquet leaks the same way.

<p align="center">
  <img src="docs/fig_maps.png" width="900"
       alt="Temperature anomaly over Europe on 17 July 2023: the truth, the store's rebuild
            with merge_gap_blocks=0 (almost identical, correlation 0.96, warm area over
            eastern Europe), and the rebuild when reads are merged within 256 KB, the new
            default (meaningless stripes)">
</p>

<sub>Temperature anomaly over Europe on 17 July 2023 (the day with the largest mean anomaly
against July 2022; it peaks over eastern Europe, around 46–54°N, 20–30°E). The middle map
is what an encrypted object store rebuilds after watching 100 threshold queries;
on this day it correlates 0.96 with the truth.</sub>

- **The store rebuilds the field.** With SkipZFP's old default, `merge_gap_blocks=0`,
  which joins only adjacent blocks, the byte ranges of 100 queries rebuild a month of
  hourly temperature to 1.1 K RMSE (last year's climatology: 2.8 K) and find the hottest
  5% of the map with F1 0.72 (null 0.07; mean of 3 seeds, 0.70–0.76). The store does
  not need to know the thresholds.
- **Merging reads within 256 KB hides most of it, and is faster.** This is the setting
  SkipZFP's paper uses, and after this study SkipZFP made it the default
  ([PR #14](https://github.com/Juhani1104/SkipZFP/pull/14)). In SkipZFP's own cloud
  measurements at 0.1% selectivity, queries with `merge_gap_blocks=0` take 49×
  (temperature) and 27× (wind speed) as long. The strongest attack found here, which uses
  where each merged read starts and ends, still finds the hottest 5% with F1 0.16
  (null 0.04).
- **Merging hides the data, not the query.** An observer who sees only how many bytes
  and responses each query gets, such as an eavesdropper on TLS, recovers the threshold
  to a median 1.0 K at 256 KB (guessing last year's median: 4.4 K). Padding the sizes to
  a public ladder still leaves it within about 3 K; only giving every query the same
  size, which reads the whole array, hides it.
- **Whole-object reads hide only what is inside an object.** Over a summer stored as 544
  tiles, the query x > 38 °C reads 93 tiles, 91 of which do reach 38 °C.
- **Encrypted Parquet leaks the same way.** pyarrow and DuckDB, with Parquet modular
  encryption, read exactly the row groups whose maximum exceeds T; 100 heat queries find
  the hottest 5% of row groups with F1 0.84 (null 0.15).

## Threat model

An honest-but-curious object store (for example a cloud bucket). The payload and the
zone map are encrypted, but object names and sizes are not, and the store sees every
range request. It knows the public SkipZFP format, so it can turn a byte offset into a
block position. It has last year's field of the same kind (public reanalysis data), but
not this year's, and not the query thresholds.

A weaker observer, such as a network eavesdropper or a store that only logs per query,
sees for each query only the bytes served and the number of responses, not the offsets.

## How the attack works

1. **Record.** For a threshold query x > T, SkipZFP reads exactly the blocks whose
   stored range contains T (the MAYBE blocks), merged into range requests. The store
   turns each request back into blocks.
2. **Order the queries.** Two queries with close thresholds read overlapping sets of
   blocks, so spectral seriation on the overlap recovers the order of the thresholds.
3. **Place each block.** A block's value is near the thresholds of the queries that read
   it, so its average position in the order ranks it. Ranks become temperatures through
   last year's distribution; unread blocks take their nearest read neighbour.

Two more attacks use structure that this ordering attack ignores:

- **Boundary.** Merging fills the space between MAYBE blocks with blocks that may not
  match, but a merged read still starts and ends at a MAYBE block, however large the
  gap. The attack keeps only these first and last blocks, places them as above, and
  spreads their anomalies to nearby blocks by Gaussian smoothing (σ = 2 blocks here;
  σ = 1 and 4 are in `results3/`).
- **Read count.** When the read sets are nested, as for aggregate queries and Parquet row
  groups below, a higher threshold reads a subset of a lower one, so the number of
  queries that read a block ranks its maximum directly, warm end known.

Scores are on 4×4×4 block means: RMSE, anomaly correlation (ACC) against last year's
climatology, and F1 of finding the hottest 5% of blocks by anomaly. Every leakage
number is also scored against the truth 12 days later as a null.

## Is it the real system?

`capture.py` writes the field with SkipZFP's codec (the paper's configuration: 8 bits per
value, 64×128×256 objects, 64×16×32 sub-chunks) and runs real queries through a store
that logs every range request. `plan.py` calls SkipZFP's own C planner and merge
function without reading the payload. For 20 queries at four merge gaps the two agree
byte for byte (about 119,000 ranges), so the large experiments use `plan.py`.

`verify3.py` repeats the checks for the later experiments:

- real `query_gt` calls on the July store and both summer stores, at `merge_gap_blocks=0`
  and 256 KB, read the same ranges as the planner byte for byte (18 queries), and the
  bytes and requests the store logs equal SkipZFP's own `QueryResult` counts;
- every block whose values straddle T is in the read set, so the map from byte offset
  to block position is right;
- a coarsened zone map (see Defenses) written into a copy of the store gives the same
  counts through SkipZFP's unchanged reader;
- shuffling the block positions drops the summer attack from F1 0.77 to 0.03 (null 0.02),
  so the attacks use only what the reads show.

`agg.py validate` does the same for aggregate queries: 20 of 20 real `aggregate_gt`
calls read the same 84,427 ranges as the planner. Both were last run with SkipZFP's code
as of 9d1913b (November 2026). Every script passes its merge gap explicitly, so the
change of SkipZFP's default does not change any result here.

## Results

July 2023 2 m temperature over Europe (128×256 at 0.25°, 704 hours), layout time-fastest
(the paper's), 100 queries with thresholds drawn uniformly between the 2nd and 98th
percentile, mean of 3 seeds.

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
boundary attack beats the ordering attack: at 256 KB only 0.2% of the blocks are first or
last blocks of a read,
yet they lift F1 from 0.07 to 0.16 (null 0.04). Merging within 256 KB leaves little
beyond geography and the daily cycle, but not nothing.

<p align="center">
  <img src="docs/fig_queries.png" width="900"
       alt="RMSE and hottest-5% F1 against number of queries: with merge_gap_blocks=0 the
            error falls below climatology after a handful of queries and F1 reaches 0.75;
            with merging within 256 KB or 1 MB both stay at the level of no information">
</p>

**What the store needs.** Five queries already give F1 0.38; the attack saturates around
50. Knowing the thresholds barely changes the result (100 queries: RMSE 1.06 K with
them, 1.10 K without; hottest-5% F1 0.68 and 0.72). Without last year's data the store
can still rank the blocks, and one physical fact, that Europe is warmer to the south,
tells it which end is warm: the signed Spearman correlation with the truth is 0.995 in
July and in January, in all 3 seeds. Two-sided range queries leak as much as one-sided
ones.

### Other months and variables

The same attack on January 2023 2 m temperature, July 2023 10 m wind speed and July 2023
precipitation (wet tail: thresholds between the 80th and 99.9th percentile), layout
time-fastest, 100 queries, 2 seeds. The null scores the same rebuild against the truth
12 days later.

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

Every field leaks with `merge_gap_blocks=0`. Merging within 256 KB removes it for wind
and precipitation, where almost every block falls inside the merged reads (99%), but
leaves some in January temperature. At 256 KB the boundary attack stays at F1 0.05 or
below for these three fields. Scores below the null mean no information: with
nearly identical read sets the rebuild degenerates.

### Aggregate queries

SUM and AVG of x > T also need the values of the IN blocks, so they read every block
whose stored maximum is above T: 13.2 MB per query at `merge_gap_blocks=0`, against
4.1 MB for a count. These read sets are nested, so the read-count attack needs no
ordering, and it scores the same as the ordering attack. Aggregates leak less than
counts: hottest-5% F1 0.51 at `merge_gap_blocks=0` and 0.06 at 256 KB (100 queries,
3 seeds).

### Fixed alert levels

A heat-monitoring client more likely asks the same public alert levels every time.
Asking x > 30 °C again and again shows the store a single read set, and at
`merge_gap_blocks=0` that read set is the alert area: F1 0.92 against the blocks whose
maximum exceeds 30 °C, where a random guess of the same size scores 0.07. With three
levels (25, 30 and 35 °C), the 35 °C area comes out with F1 0.95 (random 0.01). At
256 KB the same areas score 0.26 and 0.09 (random 0.12 and 0.03), and whole-object reads
score the random guess. A few fixed levels reveal the alert areas but not the rest of the
field (hottest-5% F1 0.005, null 0.006). One run each, since the thresholds are fixed.

### Many objects

One month is only 11 objects, and every query read all of them, so whole-object reads
were a full scan. A whole summer (June to August 2023, 2176 hours, 71.3 MB) makes 34
objects of 64 hours with the paper's object shape, or 544 when space is also cut into
16 tiles (64×32×64), as Zarr datasets often are. A query can now skip whole objects,
which saves I/O and shows which objects hold a value above T.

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
The object-level F1 values are averages over 500 random tie-breaks (`verify3.py ties`),
because many objects are read by the same number of queries.

### Encrypted Parquet

Parquet keeps a minimum and maximum per row group, and readers skip row groups by them.
With Parquet modular encryption these statistics are encrypted, but the reads are not
hidden. The same July field was written as 704 row groups of 32,768 rows in two orders:
by hour (one row group per hour), or by 16×32 tile and then hour (one row group per
tile and 64 hours, like SkipZFP's objects). A client with the key ran `count(x > T)`
through `pyarrow.dataset`, and through DuckDB's own Parquet encryption and reader over
HTTP against a server that logs every range request. In every query both read exactly
the row groups whose maximum exceeds T.

Ranking the row groups by how many of 100 heat queries (98th to 99.999th percentile)
read them, with no auxiliary data and no thresholds, 3 seeds:

| Row order | Spearman ρ with the true maximum (null) | Hottest-5% F1 (null) | MB per query, pyarrow / DuckDB | Requests per query, pyarrow / DuckDB |
|---|---|---|---|---|
| hour | 0.99 (0.33) | 0.30 (0.08) | 39.9 / 52.3 (files 66.3 / 88.0 MB) | 29 / 415 |
| tile, then hour | 0.85 (0.74) | 0.84 (0.15) | 20.5 / 22.7 (files 71.7 / 83.1 MB) | 32 / 179 |

F1 is the average over 500 random tie-breaks. Thresholds across the whole range (2nd to
98th percentile) read almost every row group (99.5% by hour, 81% by tile) and find the
hottest row groups no better than the null (pyarrow, 2 seeds).

### Only sizes

The weaker observer sees per query only the bytes served and the number of responses.
It writes last year's field in the public SkipZFP format, runs SkipZFP's planner on it
for 400 thresholds, and takes as T the one whose bytes and requests are nearest the
observed pair. Median error of the recovered threshold, 100 queries, 3 seeds:

| Read mode | July (K) | January (K) |
|---|---|---|
| adjacent blocks only (`merge_gap_blocks=0`) | 0.62 | 3.03 |
| merged within 256 KB | 1.04 | 0.94 |
| whole objects | 4.50 | 5.05 |
| null: last year's median | 4.39 | 4.71 |

At 256 KB the threshold is within about 1 K in both months, so merging does not hide
what the client asked. Whole-object reads hide it here because every query reads all 11
objects and so has the same size.

### Padding the sizes

The client can pad every query before sending it (`pad.py`): bytes up to the next rung
of a public geometric ladder with ratio r, by reading extra bytes it then discards, and
requests up to the next rung by splitting reads; or every query to the same size, the
whole array and the most requests any threshold needs on last year's field. The
attacker knows the ladder and pads its calibration the same way, so a query reveals at
most log2 of the number of rungs in bits. Ties are split by the median of the tied
thresholds. The padding is simulated on SkipZFP's planned reads; with no padding,
`pad.py` reproduces the numbers above exactly. 100 queries, 3 seeds:

| Reads | Padding | Rungs | Median error (K) | MB per query | Requests per query |
|---|---|---|---|---|---|
| July, merged within 256 KB | none | 335 | 1.04 | 20.2 | 12 |
| | ladder ×1.25 | 11 | 2.69 | 21.8 | 14 |
| | ladder ×2 | 4 | 3.12 | 22.2 | 17 |
| | same size for all | 1 | 4.39 (null 4.39) | 23.1 | 26 |
| Summer as 544 tiles, merged within 256 KB | none | 399 | 1.06 | 48.4 | 459 |
| | ladder ×1.25 | 22 | 1.13 | 55.5 | 511 |
| | ladder ×2 | 7 | 2.24 | 61.9 | 631 |
| | same size for all | 1 | 4.53 (null 4.53) | 71.3 | 528 |
| Summer as 544 tiles, whole objects | none | 151 | 2.21 | 60.2 | 459 |
| | ladder ×2 | 3 | 2.63 | 67.8 | 631 |
| | same size for all | 1 | 4.53 (null 4.53) | 71.3 | 528 |

A ladder does not hide the threshold. Even a ratio of 2, which leaves 3 to 7 sizes (at
most 1.6–2.8 bits per query), still gives it away to 2.2–3.1 K. Only giving every query
the same size reaches the null, and that size is the whole array: 14% more bytes than
256 KB merging for July and 47% more for the summer tiles, a full scan in bytes. For one
month, whole-object reads already give every query the same size, with 11 requests
instead of 26. January behaves like July (at 256 KB: 0.94 K unpadded, 3.09 K at ×2,
4.71 K with the same size, the null). The finer ladders do not order neatly: on whole
tiles a ratio of 1.1 gives 1.53 K against 2.21 K unpadded, so a little padding can even
help this attacker.

### Defenses

Each defense against its best attack, 100 queries, mean of 2 seeds. The merge gaps are
also scored against the boundary attack (3 seeds), here and in the figure.

| Defense | MB per query | Requests | Hottest-5% F1 | Best attack |
|---|---|---|---|---|
| none | 4.1 | 29,013 | 0.73 | ordering |
| random dummy reads, 1% of blocks | 4.3 | 31,359 | 0.68 | drop isolated reads, then ordering |
| random dummy reads, 20% | 7.5 | 63,487 | 0.22 | drop isolated reads, then ordering |
| batches of 16 queries (store sees only the union) | 4.1 | 29,013 | 0.19 | read frequency: rarely read blocks are extreme |
| whole 64×16×32 sub-chunk | 17.0 | 63 | 0.20 | ordering |
| merge within 256 KB | 20.1 | 12 | 0.16 | boundary (3 seeds; the attacks above reach 0.07) |
| full scan | 23.1 | 11 | – | nothing to see |

<p align="center">
  <img src="docs/fig_tradeoff.png" width="900"
       alt="Hottest-5% F1 against MB and requests per query for every defense">
</p>

**Coarse zone map.** The writer can round every block's bounds outward to one public grid
of B buckets (`bucket.py`). The record format does not change and SkipZFP's reader is
not touched: each unit just stores the grid. Every threshold inside one bucket then reads
the same blocks, so any number of queries reveals at most which pair of grid points
bounds each block, plus log2(B) bits per query. The price is decoding, since more blocks
become MAYBE. July unless marked, 100 queries, 3 seeds; at 256 KB the better of the
ordering and boundary attacks:

| Zone map | Blocks decoded per query | Hottest-5% F1, adjacent only | at 256 KB, July (null) | at 256 KB, January (null) |
|---|---|---|---|---|
| SkipZFP's (255 steps per unit) | 18% | 0.72 | 0.16 (0.04) | 0.24 (0.13) |
| 51 buckets | 24% | 0.71 | 0.15 (0.05) | 0.24 (0.14) |
| 15 buckets | 37% | 0.66 | 0.11 (0.06) | 0.28 (0.21) |
| 5 buckets | 62% | 0.42 | 0.08 (0.06) | 0.25 (0.23) |
| 3 buckets | 82% | 0.03 | 0.01 (0.01) | 0.22 (0.19) |

Five buckets together with 256 KB merging bring both months to within 0.02 of their
nulls, at 3.5× (July) and 4.2× (January) the blocks decoded, while the bytes read barely
change (21.9 against 20.2 MB per query in July). Buckets need the merging: at
`merge_gap_blocks=0`, an attacker that runs one query inside each of the 5 buckets
learns every block's pair of grid points and finds the hottest 5% with F1 0.31
(null 0.03).

<p align="center">
  <img src="docs/fig_summary.png" width="900"
       alt="Left: hottest-5% F1 against MB read per query for SkipZFP's merge gaps, whole
            objects, the coarse zone map without merging, and 5 buckets with 256 KB merging,
            which lands near the null. Right: the share of blocks the client decodes, which
            merging does not change and coarser zone maps raise">
</p>

**What the merging costs in the cloud.** SkipZFP's paper measured threshold queries on
ten years of ERA5 in Google Cloud Storage (`experiments/results/ablation.jsonl` in the
SkipZFP repository, one run, 20 repetitions each, time-fastest layout). Its experiments
use `SKIPZFP_GAP_BYTES = 256_000`, i.e. `merge_gap_blocks=4000`. At 0.1% selectivity, the
only one measured with `merge_gap_blocks=0`, the median temperature query took 16.3 s
with `merge_gap_blocks=0` (71,381 requests), 0.47 s merging within 64 KB, 0.33 s within
256 KB, 0.35 s within 850 KB, and 1.56 s for a full scan; for wind speed 14.8 s, 0.84 s,
0.56 s, 0.48 s and 1.45 s. Requests, not bytes, dominate, so the merging that hides most
of the field is also among the fastest settings.

## Recommendations

- Merge reads within about 256 KB. SkipZFP now does this by default
  ([PR #14](https://github.com/Juhani1104/SkipZFP/pull/14)): left at `None`,
  `merge_gap_blocks` allows 256 KB of unneeded bytes at the rate being read, which is
  4000 blocks at the paper's 8 bits per value. Do not set `merge_gap_blocks=0` when the
  store is not trusted.
- Treat the thresholds as visible to anyone who sees response sizes. Neither merging nor
  padding to a ladder of sizes hides them. Making every query read the same amount does,
  at the cost of a full scan in bytes; for one month, whole-object reads do this with
  the fewest requests.
- When the residue at 256 KB matters, a coarse zone map with 5 buckets removes it at
  about 4× the decoding, without changing the reader. Whole-object reads also hide the
  field inside each object, but with many small objects, which objects a query reads
  still shows where the values are.
- Do not rely on random dummy reads: real read sets are connected, dummy ones are not.
  Batching queries still shows how often each block is read.
- Encrypted Parquet has the same leak through its row-group statistics, most of all for
  tail filters on files ordered by space and then time.
- Say in SkipZFP's documentation that range requests reveal the data when the store is not
  trusted, and that merging reduces but does not remove this. Not done yet.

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
- Response sizes were used only by the weaker observer, and timing not at all.
- Padding is simulated on the planned reads: its cost in time, and what the extra reads
  show the store, were not measured.

## Related work

Leakage-abuse attacks on encrypted databases rebuild values from which records range
queries return (Kellaris et al., CCS 2016; Lacharité, Minaud and Paterson, IEEE S&P 2018;
Grubbs et al., CCS 2018). Data skipping over encrypted Parquet is supported in practice
(Ta-Shma et al., "Extensible Data Skipping"), and Felius (VLDB 2024 PhD workshop) points
out that encryption does not stop access-pattern leakage in data lakes. We did not find a
measurement of how much zone-map skipping over encrypted scientific arrays leaks, or of
what hiding it costs.

## Reproducing

Needs [libzfp](https://github.com/LLNL/zfp) 1.0 and SkipZFP installed from its
repository; the Parquet experiments also need pyarrow and DuckDB. `data/` and `stores/`
are large and not in the repository; the scripts rebuild them.

| Step | Command | Output |
|---|---|---|
| Fetch July 2022 and 2023 | `python fetch.py data` | `data/*_07.npy` |
| Real queries with logged ranges | `python capture.py OUT --gaps 0,16,250,4000 --n 5` | ranges + stats |
| Leakage grid | `python run_real.py results2/real_t2m_07.jsonl` | `results2/real_t2m_07.jsonl` |
| Defenses | `python defense.py results2/defense_t2m_07.jsonl` | `results2/defense_t2m_07.jsonl` |
| Nulls, frequency attack | `python extra.py results2/extra_t2m_07.jsonl` | `results2/extra_t2m_07.jsonl` |
| No auxiliary data, range queries | `python variants.py results2/variants_t2m_07.jsonl` | `results2/variants_t2m_07.jsonl` |
| Other months and variables | `python fetch2.py data && sh run_general.sh` | `results2/general_*.jsonl` |
| Fetch June to August 2022 and 2023 | `python fetch3.py data` | `data/*_t2m_jja.npy` |
| Boundary attack | `python boundary.py results3/boundary_t2m_07.jsonl --gaps 0,16,250,4000,15625,object`; for `t2m_01`, `ws_07`, `tp_07`: `--var VAR --seeds 2 --gaps 0,4000,15625,object` | `results3/boundary_*.jsonl` |
| Coarse zone map | `python bucket.py results3/bucket_VAR.jsonl --var VAR --seeds 3` | `results3/bucket_*.jsonl` |
| Aggregate queries | `python agg.py validate && python agg.py run results3/agg_t2m_07.jsonl` | `results3/agg_t2m_07.jsonl` |
| Fixed alert levels | `python workload.py results3/workload.jsonl` | `results3/workload.jsonl` |
| Only sizes | `python volume.py results3/volume.jsonl` and `--var t2m_01` | `results3/volume.jsonl` |
| Padding the sizes | `python pad.py results3/pad.jsonl` | `results3/pad.jsonl` |
| Orientation without auxiliary data | `python noaux.py results3/noaux.jsonl` | `results3/noaux.jsonl` |
| Many objects | `python summer.py results3/summer.jsonl` and `python summer.py results3/summer_tiles.jsonl --chunk 64,32,64` | `results3/summer*.jsonl` |
| Encrypted Parquet | `python pq_leak.py WORK results3/pq_t2m_07.jsonl --seeds 3` and `python duck_leak.py WORK results3/duck_t2m_07.jsonl` | `results3/pq_t2m_07.jsonl`, `results3/duck_t2m_07.jsonl` |
| Checks | `VERIFY_SCRATCH=DIR python verify3.py all` | printed |
| Figures | `python maps.py && python figures.py` | `docs/*.png` |
