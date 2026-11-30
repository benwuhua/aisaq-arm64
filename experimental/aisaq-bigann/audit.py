#!/usr/bin/env python3
"""Recalculate the storage and correctness checks from a saved BIGANN benchmark."""

import argparse
from collections import defaultdict
import hashlib
import json
from math import isclose
from pathlib import Path
import statistics
import struct

from bench import CASES, checked_distances, percentile, read_csv, read_peak, read_target


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_number(actual, reported, label):
    require(isclose(actual, float(reported), rel_tol=1e-10, abs_tol=1e-10),
            f"{label}: calculated {actual}, recorded {reported}")


def read_result(root, count):
    ids = (root/"result.ids.u64").read_bytes()
    distances = (root/"result.distances.u32").read_bytes()
    require(len(ids) == count * 80 and len(distances) == count * 40, f"wrong result shape: {root}")
    return ids, distances


def verify_run(root, run, truth, count):
    first, last = [list(map(int, line.split())) for line in (root/"result.window").read_text().splitlines()]
    p0, p1 = map(int, (root/"result.proc").read_text().splitlines())
    rows = read_csv(root/"result.rows.csv")
    require(len(rows) == count, f"wrong query count: {root}")
    reads = sum(int(row["reads"]) for row in rows)
    bytes_read = (last[3] - first[3]) * 512
    require(last[0] > first[0] and bytes_read == p1 - p0 == reads * 4096,
            f"device, process, and request byte counts differ: {root}")
    require(int(run["device_minus_proc_bytes"]) == 0 and run["device_clean"] == "True",
            f"accepted run failed its recorded device check: {root}")
    for field in ("device_bytes", "process_bytes", "request_bytes"):
        require(bytes_read == int(run[field]), f"wrong {field}: {root}")
    for field in ("nvme_kib_q", "process_kib_q"):
        same_number(bytes_read / 1024 / count, run[field], f"{root} {field}")
    same_number((last[1]-first[1]) / count, run["device_reads_q"], f"{root} device_reads_q")
    same_number(reads / count, run["app_reads_q"], f"{root} app_reads_q")
    same_number(percentile(rows, "latency_us", .5)/1000, run["p50_ms"], f"{root} p50")
    same_number(percentile(rows, "latency_us", .99)/1000, run["p99_ms"], f"{root} p99")
    require(read_peak(root/"memory.stats") == int(run["memory_peak_bytes"]), f"wrong peak memory: {root}")
    require(max(int(row["peak_inflight"]) for row in rows) <= 4, f"queue width exceeded: {root}")
    totals = {field: sum(int(row[field]) for row in rows) for field in
              ("co_opportunities", "co_reused", "micro_hits", "joined_hits", "expansions")}
    opportunities = totals["co_opportunities"]
    reused = totals["co_reused"]
    require(reused <= opportunities and reused == totals["micro_hits"] + totals["joined_hits"],
            f"wrong page reuse counters: {root}")
    same_number(totals["expansions"] / count, run["expansions_q"], f"{root} expansions")
    same_number(100 * reused / opportunities if opportunities else 0, run["co_hit_pct"], f"{root} co_hit_pct")
    same_number(1 + reused / reads, run["page_reuse_ratio"], f"{root} page_reuse_ratio")
    log = next(line for line in (root/"stdout").read_text().splitlines() if line.startswith("BIGANN_BENCH "))
    captured = dict(token.split("=", 1) for token in log.split()[1:])
    same_number(float(captured["qps"]), run["qps"], f"{root} QPS")
    ids, distances = read_result(root, count)
    hits = sum(len(set(got) & expected) for got, expected in zip(struct.iter_unpack("<10Q", ids), truth))
    same_number(10 * hits / count, run["recall"], f"{root} recall")
    return ids, distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Include the raw uint8 base to recompute B3 results")
    args = parser.parse_args()
    options = json.loads((args.results/"options.json").read_text())
    count = options["count"]
    expected_rounds = options["rounds"]
    truth = read_target(args.truth, count)

    parity = args.results/"w1-parity"
    n = min(count, 128)
    expected = read_result(parity/"b0", n)
    for case in ("b1", "b1-equal", "b2"):
        require(read_result(parity/case, n) == expected, f"W=1 result parity failed for {case}")
    print(f"W=1 {n} queries match for B0/B1/B1-equal/B2")
    for field, data in zip(("ids.u64", "distances.u32"), expected):
        print(f"  {field} sha256={hashlib.sha256(data).hexdigest()}")

    pairs = defaultdict(dict)
    per_case = defaultdict(list)
    b3_queries = 0
    if args.base:
        checked_distances(args.base, args.queries, *read_result(parity/"b3", n), n)
        b3_queries += n
    for run in read_csv(args.results/"runs.csv"):
        threads, rep, attempt = (int(run[key]) for key in ("threads", "rep", "attempt"))
        case = run["case"]
        require(threads in options["threads"] and int(run["width"]) == 4 and case in CASES,
                f"unexpected run: {run}")
        require(abs(float(run["recall"])-options["target"]) <= options["tolerance"]+1e-8,
                f"recall outside the accepted band: {run}")
        pair = pairs[threads, rep]
        require(case not in pair, f"duplicate run T={threads} round={rep} case={case}")
        pair[case] = run
        per_case[threads, case].append(run)
        root = args.results/f"t{threads}"/f"attempt-{attempt:02d}"/case
        ids, distances = verify_run(root, run, truth, count)
        if args.base and case == "b3":
            checked_distances(args.base, args.queries, ids, distances, count)
            b3_queries += count

    expected_pairs = {(threads, rep) for threads in options["threads"] for rep in range(expected_rounds)}
    require(set(pairs) == expected_pairs, "wrong number of paired rounds")
    for pair in pairs.values():
        require(set(pair) == set(CASES), "missing paired control")
        require(len({run["attempt"] for run in pair.values()}) == 1, "cases came from different attempts")
        require({int(run["order"]) for run in pair.values()} == set(range(len(CASES))), "invalid run order")
        for run in pair.values():
            for baseline in ("b0", "b1"):
                for metric in ("qps", "p99_ms", "nvme_kib_q"):
                    delta = 100 * (float(run[metric]) / float(pair[baseline][metric]) - 1)
                    same_number(delta, run[f"{metric}_vs_{baseline}_pct"], f"{run['case']} vs {baseline} {metric}")

    summaries = read_csv(args.results/"summary.csv")
    cases = {(int(row["threads"]), row["case"]) for row in summaries}
    require(len(summaries) == len(cases) and cases == set(per_case), "summary does not match the measured cases")
    for row in summaries:
        runs = per_case[int(row["threads"]), row["case"]]
        require(len(runs) == int(row["replicates"]) == expected_rounds, "summary has the wrong repeat count")
        for field in ("recall", "qps", "p50_ms", "p99_ms", "nvme_kib_q", "device_reads_q", "expansions_q",
                      "page_reuse_ratio", "co_hit_pct", "qps_vs_b0_pct", "nvme_kib_q_vs_b0_pct"):
            same_number(statistics.median(float(run[field]) for run in runs), row[field], f"summary {field}")
        require(int(row["memory_peak_bytes"]) == max(int(run["memory_peak_bytes"]) for run in runs),
                "summary peak does not match measured memory")

    print(f"{len(pairs)*len(CASES)} accepted runs: raw device, process and request bytes agreed exactly")
    print(f"All accepted memory peaks below 64 MiB; {len(summaries)} summary rows verified")
    if args.base:
        print(f"B3 exact squared L2 independently recomputed for {b3_queries*10} returned results")
    else:
        print("Pass --base to recompute every B3 result against the original vectors")


if __name__ == "__main__":
    main()
