"""Measure overlapped AiSAQ rerank on a single NVMe under the 64 MiB search cap."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess


# Name, graph width, prefetch policy, progress gate, combined credit bound.
CASES = (
    ("G0", 4, "off", .7, 4),
    ("G1", 4, "shared", .7, 4),
    ("G2-a50", 4, "extra", .5, 6),
    ("G2-a70", 4, "extra", .7, 6),
    ("G2-a85", 4, "extra", .85, 6),
    ("G3", 6, "off", .7, 6),
)
LIMIT = 64 * 1024 * 1024


def percentile(rows, key, fraction):
    values = sorted(float(row[key]) for row in rows)
    return values[math.ceil(fraction * len(values)) - 1] / 1000


def memory_peak(stderr):
    lines = stderr.splitlines()
    if "oom_kill" in stderr:  # cgroup v2, peak precedes the key/value events
        events = dict(line.split() for line in lines if len(line.split()) == 2)
        if int(events.get("oom_kill", 0)):
            raise ValueError("search was killed by its cgroup")
        peak = int(next(line for line in reversed(lines) if line.isdecimal()))
    else:  # cgroup v1, the cap helper prints peak followed by failcnt
        peak, _ = (int(line) for line in lines[-2:])
    if not 0 < peak <= LIMIT:
        raise ValueError(f"cgroup peak outside the 64 MiB budget: {peak}")
    return peak / 2**20


def reference(path, n):
    data = path.read_bytes()
    queries, depth = struct.unpack_from("<II", data)
    if queries != n or depth < 10 or len(data) != 8 + queries * depth * 8:
        raise ValueError("truth file does not match query count or DiskANN format")
    split = 8 + 4 * n * depth
    ids = struct.iter_unpack(f"<{depth}I", memoryview(data)[8:split])
    distances = struct.iter_unpack(f"<{depth}f", memoryview(data)[split:])
    return [{item for item, distance in zip(row, ds) if distance <= ds[9]}
            for row, ds in zip(ids, distances)]


def output_files(prefix):
    return (Path(f"{prefix}_ids.i64").read_bytes(), Path(f"{prefix}_distances.f32").read_bytes())


def different_queries(a, b, n):
    return sum(any(x[i * size : (i + 1) * size] != y[i * size : (i + 1) * size]
                   for (x, y), size in zip(zip(a, b), (80, 40))) for i in range(n))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def one_run(args, truth, case, depth, threads, candidates, root, verify=False):
    root.mkdir()
    name, width, policy, alpha, total = case
    prefix = root / "result"
    config = {
        "ANN_LAYOUT": "sq64", "ANN_LAYOUT_FILE": str(args.graph), "ANN_LAYOUT_PIVOTS": str(args.pivots),
        "ANN_HOT_IDS": str(args.hot_ids) if args.hot_ids else "", "ANN_HOT_ID_BYTES": str(args.hot_id_bytes),
        "ANN_SCHEDULE": "rolling", "ANN_BLOCK_PAGES": "1", "ANN_GROUP": "0",
        "ANN_IO_BACKEND": "uring", "ANN_SQPOLL": "0", "ANN_THREADS": str(threads), "ANN_WIDTH": str(width),
        "ANN_WINDOW": f"{prefix}.window", "ANN_BLOCK_DEVICE": args.device,
        "RR_C": str(candidates), "RR_WIDTH": "2", "RR_FORMAT": args.format, "RR_SCHEDULE": "rolling",
        "RR_POOL": str(args.pool), "RR_OFFSET": str(args.pool_offset), "RR_STRIDE": str(args.pool_stride),
        "RR_PREFETCH": policy, "RR_PREFETCH_ALPHA": str(alpha), "RR_PREFETCH_VERIFY": str(int(verify)),
        "OPENBLAS_NUM_THREADS": "1", "OMP_DYNAMIC": "false",
        "AISAQ_CGROUP_STATS": str(root / "memory.stats"),
    }
    cap = Path(__file__).with_name("run-capped.sh").resolve()
    command = ["taskset", "-c", args.cpus, "bash", str(cap), str(args.search), "search",
               str(args.queries), str(args.pivots), str(depth), str(prefix)]
    (root / "command.json").write_text(json.dumps({"args": command, "env": config}, indent=2) + "\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ANN_", "RR_"))}
    run = subprocess.run(command, env={**env, **config}, text=True, capture_output=True)
    (root / "stdout").write_text(run.stdout)
    (root / "stderr").write_text(run.stderr)
    if run.returncode:
        raise RuntimeError(f"{name} exited {run.returncode}. See {root}/stderr.")
    bench = next(line for line in run.stdout.splitlines() if line.startswith("BENCH_AISAQ "))
    fields = dict(token.split("=", 1) for token in bench.split()[1:])
    n = len(truth)
    if int(fields["queries"]) != n or int(fields["verified_queries"]) != (n if verify else 0):
        raise ValueError("runner query or verification count mismatch")
    peak_mib = memory_peak((root / "memory.stats").read_text())
    ids, distances = output_files(prefix)
    if len(ids) != 80 * n or len(distances) != 40 * n:
        raise ValueError("incorrect result file length")
    if verify:
        return prefix

    with Path(f"{prefix}_queries.csv").open(newline="") as file:
        counters = list(csv.DictReader(file))
    if [int(row["query_row"]) for row in counters] != list(range(n)):
        raise ValueError("per-query counters missing or out of order")
    ready = inflight = issued = final = rerank_bytes = rerank_reads = 0
    total_peak = 0
    for row in counters:
        hits = int(row["prefetch_ready"]) + int(row["prefetch_inflight"])
        attempted, needed = int(row["prefetch_issued"]), int(row["rerank_candidates"])
        peak = int(row["total_io_peak"])
        if (not 0 <= hits <= min(needed, attempted) <= candidates or attempted > candidates or
                int(row["rerank_reads"]) != needed + attempted - hits or peak > total or
                (policy == "off" and attempted)):
            raise ValueError(f"invalid prefetch counters or credits at query {row['query_row']}")
        ready += int(row["prefetch_ready"])
        inflight += int(row["prefetch_inflight"])
        issued += attempted
        final += needed
        rerank_bytes += int(row["rerank_bytes"])
        rerank_reads += int(row["rerank_reads"])
        total_peak = max(total_peak, peak)
    before, after = [list(map(int, line.split())) for line in Path(f"{prefix}.window").read_text().splitlines()]
    sectors = after[3] - before[3]  # /sys/block/.../stat read sectors, preceded by monotonic timestamp
    if after[0] <= before[0] or sectors <= 0:
        raise ValueError("empty or invalid NVMe measurement window")
    hits = sum(len(set(ids) & expected) for ids, expected in zip(struct.iter_unpack("<10q", ids), truth))
    return prefix, {
        "recall_pct": 10 * hits / n, "qps": float(fields["qps"]),
        "p50_ms": float(fields["p50_ms"]), "p99_ms": float(fields["p99_ms"]),
        "graph_p50_ms": percentile(counters, "total_us", .50), "graph_p99_ms": percentile(counters, "total_us", .99),
        "tail_p50_ms": percentile(counters, "rerank_us", .50), "tail_p99_ms": percentile(counters, "rerank_us", .99),
        "coverage_pct": 100 * (ready + inflight) / final if final else None,
        "useful_pct": 100 * (ready + inflight) / issued if issued else None,
        "prefetch_issued": issued, "prefetch_ready": ready, "prefetch_inflight": inflight,
        "rerank_kib_q": rerank_bytes / 1024 / n,
        "rerank_request_bytes": rerank_bytes / rerank_reads if rerank_reads else None,
        "nvme_kib_q": sectors * .5 / n, "process_kib_q": int(fields["storage_read_bytes"]) / 1024 / n,
        "requested_kib_q": int(fields["io_bytes"]) / 1024 / n, "peak_mib": peak_mib, "total_peak": total_peak,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("search", "queries", "truth", "graph", "pivots", "pool", "lock", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--hot-ids", type=lambda path: Path(path).resolve())
    parser.add_argument("--hot-id-bytes", type=int, choices=(4, 8), default=4)
    parser.add_argument("--format", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--pool-offset", type=int, default=0)
    parser.add_argument("--pool-stride", type=int, default=0)
    parser.add_argument("--threads", nargs="+", type=int, choices=(4, 32), default=(4, 32))
    parser.add_argument("--caps", nargs="+", type=int, choices=(16, 50), default=(16, 50))
    parser.add_argument("--depth", type=int, default=325)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cpus", default="96-127")
    parser.add_argument("--device", default="nvme0n1")
    args = parser.parse_args()
    if (args.rounds < 1 or args.depth < max(args.caps) or args.pool_offset < 0 or args.pool_stride < 0
            or len(set(args.threads)) != len(args.threads) or len(set(args.caps)) != len(args.caps)):
        parser.error("invalid depth, rounds, pool geometry or duplicate benchmark points")
    with args.queries.open("rb") as file:
        n, dim = struct.unpack("<II", file.read(8))
    if not n or dim != 1024 or args.queries.stat().st_size != 8 + n * dim * 4:
        parser.error("invalid query fbin")
    truth = reference(args.truth, n)
    paths = [args.search, args.queries, args.truth, args.graph, args.pivots, args.pool, args.lock]
    if args.hot_ids:
        paths.append(args.hot_ids)
    stats = {str(path): {"size": path.stat().st_size, "inode": path.stat().st_ino} for path in paths}
    if args.graph.stat().st_dev != args.pool.stat().st_dev:
        parser.error("the graph and rerank pool must be on the same NVMe filesystem")
    mount = subprocess.check_output(["findmnt", "-n", "-o", "SOURCE", "-T", str(args.graph)], text=True).strip()
    ancestors = subprocess.check_output(["lsblk", "-nrs", "-o", "NAME", mount], text=True).split()
    if args.device not in ancestors or not args.device.startswith("nvme"):
        parser.error(f"the graph and pool do not resolve to {args.device}")

    results, summary = [], []
    randomizer = random.Random(43017)
    with args.lock.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True)
        metadata = {"inputs": stats, "search_sha256": hashlib.sha256(args.search.read_bytes()).hexdigest(),
                    "queries": n, "seed": 43017, "options": vars(args)}
        (args.output / "inputs.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
        for candidates in args.caps:
            for threads in args.threads:
                root = args.output / f"c{candidates}-t{threads}"
                root.mkdir()
                tested = {}
                for rep in range(args.rounds):
                    order = list(CASES)
                    randomizer.shuffle(order)
                    pair = {}
                    for place, case in enumerate(order):
                        prefix, metrics = one_run(args, truth, case, args.depth, threads, candidates,
                                                  root / f"r{rep}-{case[0]}")
                        pair[case[0]] = (prefix, place, metrics)
                    baseline = pair["G0"][2]
                    wider_graph = pair["G3"][2]
                    g0 = output_files(pair["G0"][0])
                    for case in CASES:
                        name = case[0]
                        prefix, place, metrics = pair[name]
                        row = {"candidates": candidates, "threads": threads, "case": name, "rep": rep,
                               "order": place, **metrics,
                               "qps_change_pct": 100 * (metrics["qps"] / baseline["qps"] - 1),
                               "p99_change_pct": 100 * (metrics["p99_ms"] / baseline["p99_ms"] - 1),
                               "p99_vs_g3_pct": 100 * (metrics["p99_ms"] / wider_graph["p99_ms"] - 1),
                               "nvme_change_pct": 100 * (metrics["nvme_kib_q"] / baseline["nvme_kib_q"] - 1),
                               "rows_different_from_g0": different_queries(output_files(prefix), g0, n)}
                        tested.setdefault(name, []).append(row)
                        results.append(row)
                    write_csv(args.output / "runs.csv", results)
                for case in CASES:
                    name, _, mode, _, _ = case
                    checked = mode != "off"
                    if checked:
                        one_run(args, truth, case, args.depth, threads, candidates, root / f"verify-{name}", True)
                    group = tested[name]
                    measures = {key: statistics.median(values) if (values := [row[key] for row in group
                                                                                if row[key] is not None]) else None
                                for key in group[0] if key not in {"candidates", "threads", "case", "rep", "order"}}
                    summary.append({"candidates": candidates, "threads": threads, "case": name,
                                    "fixed_candidate_rows_verified": n if checked else 0, **measures,
                                    "passes_gates": checked and (measures["coverage_pct"] or 0) >= 70
                                    and (measures["useful_pct"] or 0) >= 80 and measures["nvme_change_pct"] < 2})
                    write_csv(args.output / "summary.csv", summary)
                print(f"C={candidates}, T={threads}: {args.rounds} paired rounds and fixed-candidate checks", flush=True)


if __name__ == "__main__":
    main()
