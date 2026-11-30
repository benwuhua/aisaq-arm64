# BIGANN-10M compact graph experiment

The layout stores 128-dimensional uint8 vectors, a Vamana R32 topology built with Lbuild=100, and 16-byte PQ codes. The search frontier uses PQ for candidate selection. The result heap uses the exact integer squared L2 distance to the raw vector in each loaded node. The benchmark uses no rerank pool or extra reads for result distances.

| Case | Physical layout | Static hot set and query behavior |
| --- | --- | --- |
| B0 | One node per 4 KiB page, in original order | Rank the original nodes by indegree and cache the top 4,080 |
| B1 | Four nodes per 4 KiB page, in original order | Cache 4,080 ranked pages. A query reuses siblings when it later selects them for expansion |
| B1-equal | B1 file | Grant static hits to exactly the same original IDs as B0 |
| B2 | Four nodes per 4 KiB page, grouped by Starling LDG | Same policy as B1 on the remapped pages. Preserve the original order of each node's neighbors |
| B3 | B2 file and hot set | Score all valid siblings when a page is loaded during a query. Select nodes for graph expansion via the same frontier as B2 |

A 4 KiB header contains the `BIGLAY01` magic, little-endian u64 row count, page count and physical entry ID, and little-endian u32 dimension, degree bound, PQ byte count, slots per page and slot size. The entry PQ code starts at byte 64. A 1,024-byte slot contains the original ID at byte 0, degree at 8, raw vector at 16, 32 physical u40 neighbor IDs at 144, and 32 neighbor PQ codes at 304. `UINT64_MAX` marks an unused slot. A graph read always requests a single aligned 4,096-byte page. The 10M B0 file is 38.15 GiB. B1 and B2 are each 9.54 GiB. B3 shares the B2 file.

The static manifest is a list of little-endian u64 page numbers and u64 masks of eligible slots. All layouts use the same original-ID ranking (descending indegree, then ascending original ID). The cache allocates at most 4,080 data pages plus a 64 KiB page index under its 16 MiB budget. A query has its own bounded 64-node cache and can also join a matching in-flight read.

## Build and prepare

Use an ARM64 Linux host with GCC, OpenMP, libaio and liburing development headers, pkg-config, Python 3.11 with NumPy, and cgroup memory accounting. Use a benchmark NVMe with at least 58 GiB free for the three graphs plus inputs. Use tmpfs for native build intermediates and measurement output, with separate directories per run.

```bash
bash experimental/aisaq-bigann/build.sh

bash experimental/aisaq-bigann/prepare_inputs.sh \
  "$bigann_100m" "$job" "$scratch" "$vamana_builder" "$starling_partitioner"

bin=experimental/aisaq-bigann/build
python3 experimental/aisaq-bigann/tests/verify_pack.py --fixture "$fixture" --packer "$bin/bigann_pack"
"$bin/bigann_pack" "$scratch/native/ann_disk.index" "$scratch/native/ann_pq_compressed.bin" \
  "$job/inputs/starling.p4" "$job/layouts"
python3 experimental/aisaq-bigann/tests/verify_pack.py \
  "$scratch/native/ann_disk.index" "$scratch/native/ann_pq_compressed.bin" \
  "$job/inputs/starling.p4" "$job/layouts"
```

The 100M source directory contains `base.u8bin` and `query.u8bin` in DiskANN uint8 matrix format. The preparation script builds the prefix of 10,000,000 rows, takes public queries 0–999 for measurement and 1,000–1,999 for initial calibration, and verifies the official top-100 squared distances for both cohorts. It builds a single native graph and exports the pivot sidecars from its M16 codebook. The Starling partitioner is the upstream LDG tool with support for the exported native adjacency file, invoked at four nodes per page with one LDG iteration. The preparation manifest records input and tool hashes. [BIGANN dataset registry](https://github.com/harsha-simhadri/big-ann-benchmarks/blob/main/benchmark/datasets.py), [Starling](https://github.com/zilliztech/starling/tree/17dc3e8a011533a62374445f53963e951b72883a), [Starling LDG](https://github.com/SonglinLife/SSD_BASED_PLAN/tree/ee8c04d2dbca4306636578f37992ee5c4c8f429f).

## Run and audit

Stage the input vectors, queries, truth, pivot sidecars and hot manifests in tmpfs so verification and log writes cannot affect the NVMe read window. Keep the graph files on the benchmark NVMe. Run with access to create the memory cgroup and use the benchmark lock shared by jobs on the test disk.

```bash
cp "$job"/inputs/{base.10m.u8bin,query.*.u8bin,truth.*.bin,pivots.bin*} "$scratch/"
cp "$job"/layouts/*.hot "$scratch/"
python3 experimental/aisaq-bigann/bench.py \
  --search "$bin/bigann_search" --base "$scratch/base.10m.u8bin" \
  --queries "$scratch/query.eval.u8bin" --truth "$scratch/truth.eval.bin" \
  --cal-queries "$scratch/query.calibration.u8bin" --cal-truth "$scratch/truth.calibration.bin" \
  --pivots "$scratch/pivots.bin" --lock "$benchmark_lock" --device nvme0n1 \
  --b0 "$job/layouts/b0.biglay" --b1 "$job/layouts/b1.biglay" --b2 "$job/layouts/b2.biglay" \
  --hot-b0 "$scratch/b0.hot" --hot-b1 "$scratch/b1.hot" \
  --hot-b1-equal "$scratch/b1-equal.hot" --hot-b2 "$scratch/b2.hot" \
  --cpus-4 96-99 --cpus-32 96-127 --output "$scratch/results"
```

The harness checks bitwise equality of original IDs and squared distances across B0, B1, B1-equal and B2 with W=1 on 128 queries. It recomputes every B3 returned distance from the base vector. It calibrates L for each case and thread count, verifies the candidate value with pilots on the measurement cohort, then freezes it before timing. Recall@10 accepts all original IDs tied at the tenth ground-truth distance.

Each accepted round contains all five cases at W=4 in shuffled order. Runs use `O_DIRECT`, io_uring with SQPOLL=0, and a fresh 64 MiB cgroup with swap disabled. The audit requires block-device sectors × 512, process `read_bytes`, and requested pages × 4,096 to agree in integer bytes. It requires peak cgroup memory strictly below 64 MiB and Recall@10 from 94.8% to 95.2%. Cgroup v1 reports `memory.max_usage_in_bytes`; v2 reports `memory.peak`. Calibration and pilot runs are excluded from `runs.csv`. Rejected paired rounds and raw logs are retained.

`co_hit_pct` divides later expansions served by an earlier physical fetch by the valid sibling opportunities on physical reads. The same reuse count divided by physical reads plus one gives `page_reuse_ratio`. Both exclude static-cache hits and B3's extra exact scores that do not lead to expansion. `summary.csv` reports medians of accepted runs and the maximum measured memory peak. Percentage changes are medians of within-round changes. The 32-thread platform gate requires at least 20% QPS growth and at least 20% lower device bytes vs B0, plus higher QPS and lower device bytes vs B1 together in at least four of five paired rounds.

Recalculate the reported results from the raw logs and result files with the offline audit. Pass the base file to independently recompute B3 distances.

```bash
python3 experimental/aisaq-bigann/audit.py "$scratch/results" \
  --truth "$scratch/truth.eval.bin" --queries "$scratch/query.eval.u8bin" \
  --base "$scratch/base.10m.u8bin"
```
