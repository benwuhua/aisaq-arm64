"""Paired BIGANN 128D / BIGLAY01 benchmark with a raw storage-counter gate."""

import argparse
import csv
import fcntl
import json
from math import ceil
import mmap
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess


CASES = ("b0", "b1", "b1-equal", "b2", "b3")
LIMIT = 64 * 2**20


def read_target(path, count):
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"missing truth header: {path}")
    rows, depth = struct.unpack_from("<II", raw)
    if rows < count or depth <= 10 or len(raw) != 8 + rows * depth * 8:
        raise ValueError(f"invalid DiskANN truth shape: {path}")
    split = 8 + 4 * rows * depth
    ids = struct.iter_unpack(f"<{depth}I", raw[8:split])
    distances = struct.iter_unpack(f"<{depth}f", raw[split:])
    targets = []
    for query, row, ds in zip(range(count), ids, distances):
        if sorted(ds) != list(ds) or not 0 <= ds[0] <= ds[9] < ds[-1] or len(set(row)) != depth:
            raise ValueError(f"incomplete or malformed truth for query {query}: {path}")
        targets.append({node for node, d in zip(row, ds) if d <= ds[9]})
    return targets


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_peak(path):
    lines = path.read_text().splitlines()
    if len(lines) < 2:
        raise ValueError(f"missing cgroup statistics: {path}")
    peak = int(lines[0])
    if len(lines) == 2:
        failed = int(lines[1])
    else:
        events = {key: int(value) for key, value in map(str.split, lines[1:])}
        failed = events.get("oom", 0) + events.get("oom_kill", 0)
        # Cgroup v2 memory.max can report reclaim retries without a charge failure.
    if not 0 < peak < LIMIT or failed:
        raise ValueError(f"cgroup cap not clean: peak={peak}, failures={failed}, {path}")
    return peak


def percentile(rows, field, fraction):
    values = sorted(float(row[field]) for row in rows)
    return values[ceil(len(values) * fraction) - 1]


def checked_distances(base, queries, found, labels, count):
    all_queries = queries.read_bytes()
    with base.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as vectors:
        rows, dim = struct.unpack_from("<II", vectors)
        if dim != 128 or len(vectors) != 8 + 128 * rows:
            raise ValueError(f"invalid base vector shape: {base}")
        for row, ids, ds in zip(range(count), struct.iter_unpack("<10Q", found),
                                struct.iter_unpack("<10I", labels)):
            q = all_queries[8 + row * 128:8 + (row + 1) * 128]
            for node, reported in zip(ids, ds):
                if node >= rows:
                    raise ValueError(f"wrong node ID {node} at query {row}")
                actual = sum((x-y)**2 for x, y in zip(q, vectors[8 + node*128:8 + (node+1)*128]))
                if reported != actual:
                    raise ValueError(f"wrong squared distance at query {row}, node {node}: {reported} != {actual}")


def run_case(args, settings, truth, case, threads, width, depth, count, work, query_file=None):
    work.mkdir()
    prefix = work / "result"
    graph, hot = settings[case]
    query_file = query_file or args.queries
    cap = Path(__file__).resolve().parents[1] / "aisaq-bge/tools/run-capped.sh"
    cpus = args.cpus_4 if threads == 4 else args.cpus_32
    tool_args = ["taskset", "-c", cpus, "bash", str(cap), str(args.search),
                 "--graph", str(graph), "--pivots", str(args.pivots), "--query", str(query_file),
                 "--offset", "0", "--count", str(count), "--depth", str(depth), "--threads", str(threads),
                 "--width", str(width), "--mode", case, "--hot-pages", str(hot), "--out", str(prefix)]
    settings_env = {
        "ANN_WINDOW": f"{prefix}.window", "ANN_BLOCK_DEVICE": args.device,
        "ANN_IO_BACKEND": "uring", "ANN_SQPOLL": "0", "OMP_DYNAMIC": "false",
        "OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OPENBLAS_NUM_THREADS": "1",
        "AISAQ_CGROUP_STATS": str(work / "memory.stats"),
    }
    env = dict(os.environ, **settings_env)
    (work/"command.json").write_text(json.dumps({"args": tool_args, "benchmark_env": settings_env}, indent=2) + "\n")
    p = subprocess.run(tool_args, env=env, capture_output=True, text=True)
    (work/"stdout").write_text(p.stdout)
    (work/"stderr").write_text(p.stderr)
    if p.returncode:
        raise RuntimeError(f"{case} failed with exit code {p.returncode}: {work/'stderr'}")
    peak = read_peak(work/"memory.stats")
    log = next(line for line in p.stdout.splitlines() if line.startswith("BIGANN_BENCH "))
    reported = dict(token.split("=",1) for token in log.split()[1:])
    ids = Path(f"{prefix}.ids.u64").read_bytes()
    distances = Path(f"{prefix}.distances.u32").read_bytes()
    if count != int(reported["queries"]) or len(ids) != 80*count or len(distances) != 40*count:
        raise ValueError(f"wrong result shape: {prefix}")
    hit = 0
    for query, (returned, squared, expected) in enumerate(zip(
        struct.iter_unpack("<10Q", ids), struct.iter_unpack("<10I", distances), truth
    )):
        if len(set(returned)) != 10 or max(returned) >= args.base_rows:
            raise ValueError(f"invalid result IDs at query {query}: {prefix}")
        pairs = list(zip(squared, returned))
        if pairs != sorted(pairs) or squared[-1] > 128*255**2:
            raise ValueError(f"results violate exact squared L2 order at query {query}: {prefix}")
        hit += len(set(returned) & expected)
    rows = read_csv(Path(f"{prefix}.rows.csv"))
    if len(rows) != count or [int(row["query"]) for row in rows] != list(range(count)):
        raise ValueError(f"wrong counter row count: {prefix}")
    counters = {k:sum(int(row[k]) for row in rows) for k in (
        "expansions","reads","static_hits","micro_hits","joined_hits","co_opportunities","co_reused","free_scores")}
    if (counters["expansions"] != counters["reads"] + counters["static_hits"] + counters["micro_hits"] + counters["joined_hits"]
            or counters["co_reused"] != counters["micro_hits"] + counters["joined_hits"]
            or counters["co_reused"] > counters["co_opportunities"]):
        raise ValueError(f"wrong expansion accounting: {prefix}")
    if any(int(row["peak_inflight"]) > width for row in rows):
        raise ValueError(f"shared admission exceeded W={width}: {prefix}")
    if case == "b3":
        checked_distances(args.base, query_file, ids, distances, count)
    first,last = [list(map(int, line.split())) for line in Path(f"{prefix}.window").read_text().splitlines()]
    proc_first,proc_last = list(map(int,Path(f"{prefix}.proc").read_text().splitlines()))
    proc_bytes = proc_last-proc_first
    app_bytes = counters["reads"]*4096
    dev_bytes = (last[3]-first[3])*512
    if (proc_bytes != int(reported["process_read_bytes"]) or app_bytes != int(reported["application_read_bytes"])
            or last[0] <= first[0] or dev_bytes < 0 or proc_bytes < 0):
        raise ValueError(f"wrong storage counter accounting: {prefix}")
    metrics = {
        "case":case,"threads":threads,"width":width,"L":depth,"recall":10*hit/count,
        "qps":float(reported["qps"]),"p50_ms":percentile(rows,"latency_us",.5)/1000,
        "p99_ms":percentile(rows,"latency_us",.99)/1000,"expansions_q":counters["expansions"]/count,
        "app_reads_q":counters["reads"]/count,"device_reads_q":(last[1]-first[1])/count,
        "nvme_kib_q":dev_bytes/1024/count,"process_kib_q":proc_bytes/1024/count,
        "device_bytes":dev_bytes,"process_bytes":proc_bytes,"request_bytes":app_bytes,
        "device_minus_proc_bytes":dev_bytes-proc_bytes,
        "co_hit_pct":(100*counters["co_reused"]/counters["co_opportunities"] if counters["co_opportunities"] else 0),
        "page_reuse_ratio":(counters["reads"]+counters["co_reused"])/counters["reads"] if counters["reads"] else None,
        "static_hits_q":counters["static_hits"]/count,"free_scores_q":counters["free_scores"]/count,
        "co_opportunities":counters["co_opportunities"],"co_reused":counters["co_reused"],
        "memory_peak_bytes":peak,"hot_nodes":int(reported["hot_nodes"]),"hot_pages":int(reported["hot_pages"]),
        "hot_bytes":int(reported["hot_bytes"]),"device_clean":dev_bytes==proc_bytes==app_bytes
    }
    if metrics["hot_bytes"] > 16*2**20:
        raise ValueError(f"static cache over limit: {prefix}")
    return metrics, (ids,distances)


def calibrate(args, settings, truth, case, threads, work, query_file, initial, repeats):
    work.mkdir()
    results = {}
    target = args.target

    def sample(depth):
        if depth not in results:
            observations = []
            for rep in range(repeats):
                run, _ = run_case(args, settings, truth, case, threads, 4, depth, len(truth),
                                  work/f"L{depth}-{rep}", query_file)
                observations.append(run["recall"])
            results[depth] = observations
            print(f"{work.name} T={threads} {case} L={depth} recall={observations}", flush=True)
        return statistics.median(results[depth])

    def best_depth():
        return min(results, key=lambda x: (abs(statistics.median(results[x])-target), x))

    low = high = initial
    center = sample(initial)
    if abs(center-target) > .06:
        if center < target:
            while high < args.max_depth and sample(high) < target:
                low, high = high, min(2*high, args.max_depth)
            sample(high)
        else:
            while low > 10 and sample(low) > target:
                low, high = max(10, low//2), low
            sample(low)
    while high-low > 1 and len(results) < 18:
        if abs(sample(best_depth())-target) <= .06:
            break
        mid = (low+high)//2
        if sample(mid) < target:
            low = mid
        else:
            high = mid
    best = best_depth()
    if repeats > 1 and any(abs(x-target) > args.tolerance+1e-8 for x in results[best]):
        for depth in (best-1, best+1, best-2, best+2):
            if 10 <= depth <= args.max_depth:
                sample(depth)
        qualified = [depth for depth, scores in results.items()
                     if all(abs(score-target) <= args.tolerance+1e-8 for score in scores)]
        if qualified:
            best = min(qualified, key=lambda x: (abs(statistics.median(results[x])-target), x))
    (work/"recall.json").write_text(json.dumps({"selected_L": best, "recall_pct": results}, indent=2) + "\n")
    if abs(sample(best)-target) > args.tolerance+1e-8:
        raise ValueError(f"no matching recall for T={threads} {case}: L={best}, {results[best]}")
    return best


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("search","base","queries","truth","pivots","lock","output","b0","b1","b2",
                 "hot-b0","hot-b1","hot-b1-equal","hot-b2"):
        parser.add_argument(f"--{name}",required=True,type=lambda x:Path(x).resolve())
    parser.add_argument("--cpus-4",default="96-99")
    parser.add_argument("--cpus-32",default="96-127")
    parser.add_argument("--cal-queries",type=lambda x:Path(x).resolve())
    parser.add_argument("--cal-truth",type=lambda x:Path(x).resolve())
    parser.add_argument("--device",default="nvme0n1")
    parser.add_argument("--count",type=int,default=1000)
    parser.add_argument("--rounds",type=int,default=5)
    parser.add_argument("--threads",nargs="+",type=int,choices=(4,32),default=(4,32))
    parser.add_argument("--target",type=float,default=95.0)
    parser.add_argument("--tolerance",type=float,default=.2)
    parser.add_argument("--max-depth",type=int,default=2048)
    parser.add_argument("--audit-depth",type=int,default=128)
    parser.add_argument("--attempts",type=int,default=18)
    args=parser.parse_args()
    if args.count<100 or args.rounds<1 or args.max_depth<128 or args.attempts<args.rounds or args.audit_depth<10:
        parser.error("at least 100 queries, one round, and valid attempt/depth limits are required")
    if bool(args.cal_queries)!=bool(args.cal_truth):
        parser.error("specify both separate calibration inputs or neither")
    if not 0 < args.target <= 100 or not 0 < args.tolerance <= 100:
        parser.error("target and tolerance must be positive percentages")
    with args.base.open("rb") as f:
        args.base_rows, dim = struct.unpack("<II", f.read(8))
    if dim != 128 or args.base.stat().st_size != 8+args.base_rows*dim:
        parser.error(f"invalid base vector file: {args.base}")
    for query in filter(None,(args.queries,args.cal_queries)):
        with query.open("rb") as f:
            rows,dim=struct.unpack("<II",f.read(8))
        if dim!=128 or rows<args.count or query.stat().st_size!=8+rows*dim:
            parser.error(f"query ubin does not match requested count: {query}")
    if len({x.stat().st_dev for x in (args.b0,args.b1,args.b2)})!=1:
        parser.error("all graph layouts must be on the same NVMe filesystem")
    mount=subprocess.check_output(["findmnt","-n","-o","SOURCE","-T",str(args.b0)],text=True).strip()
    devices=subprocess.check_output(["lsblk","-nrs","-o","NAME",mount],text=True).split()
    if args.device not in devices or not args.device.startswith("nvme"):
        parser.error(f"graph files do not resolve to {args.device}")
    truth=read_target(args.truth,args.count)
    calibration_truth=read_target(args.cal_truth,args.count) if args.cal_truth else truth
    settings={"b0":(args.b0,args.hot_b0),"b1":(args.b1,args.hot_b1),
              "b1-equal":(args.b1,args.hot_b1_equal),"b2":(args.b2,args.hot_b2),
              "b3":(args.b2,args.hot_b2)}
    summary=[]
    timed=[]
    rejected=[]
    with args.lock.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        args.output.mkdir(parents=True)
        (args.output/"options.json").write_text(json.dumps(vars(args),default=str,indent=2)+"\n")
        parity=args.output/"w1-parity"
        parity.mkdir()
        n=min(128,len(truth))
        same={}
        for case in CASES:
            _,same[case]=run_case(args,settings,truth,case,4,1,args.audit_depth,n,parity/case)
        for case in ("b1","b1-equal","b2"):
            if same[case]!=same["b0"]:
                raise ValueError(f"W1 bitwise parity failed: b0 versus {case}")
        print(f"W1 parity passed on {n} queries for b0/b1/b1-equal/b2; b3 exact distances verified",flush=True)
        rng=random.Random(43019)
        for threads in args.threads:
            root=args.output/f"t{threads}"
            root.mkdir()
            seeds = {}
            depths = {}
            for case in CASES:
                if args.cal_queries:
                    seeds[case] = calibrate(args, settings, calibration_truth, case, threads,
                                            root/f"calibration-{case}", args.cal_queries, 128, 1)
                depths[case] = calibrate(args, settings, truth, case, threads, root/f"pilot-{case}",
                                         args.queries, seeds.get(case, 128), 3)
            (root/"depths.json").write_text(json.dumps({"calibration_L": seeds, "frozen_L": depths}, indent=2)+"\n")
            accepted=[]
            for attempt in range(args.attempts):
                order=list(CASES)
                rng.shuffle(order)
                attempt_root=root/f"attempt-{attempt:02d}"
                attempt_root.mkdir()
                pair={}
                for position,case in enumerate(order):
                    result,_=run_case(args,settings,truth,case,threads,4,depths[case],len(truth),attempt_root/case)
                    pair[case]=dict(attempt=attempt,order=position,**result)
                bad_device = [case for case, row in pair.items() if not row["device_clean"]]
                bad_recall = [case for case, row in pair.items() if abs(row["recall"]-args.target)>args.tolerance+1e-8]
                if bad_device or bad_recall:
                    reason = f"device={','.join(bad_device)} recall={','.join(bad_recall)}"
                    rejected.extend(dict(row, rejection=reason) for row in pair.values())
                    write_csv(args.output/"rejected.csv",rejected)
                    print(f"T={threads} attempt {attempt} rejected: {reason}",flush=True)
                    continue
                for case,metrics in pair.items():
                    for mode in ("b0","b1"):
                        for key in ("qps","p99_ms","nvme_kib_q"):
                            metrics[f"{key}_vs_{mode}_pct"]=100*(metrics[key]/pair[mode][key]-1)
                    timed.append(dict(rep=len(accepted),**metrics))
                accepted.append(pair)
                write_csv(args.output/"runs.csv",timed)
                print(f"T={threads}: accepted paired round {len(accepted)}/{args.rounds}",flush=True)
                if len(accepted)==args.rounds:
                    break
            if len(accepted)!=args.rounds:
                raise RuntimeError(f"only {len(accepted)} clean paired rounds completed at {threads} threads")
            for case in CASES:
                selected=[entry[case] for entry in accepted]
                metrics={key:statistics.median(row[key] for row in selected) for key in selected[0]
                         if key not in {"attempt","order","case","threads","width","device_clean"}}
                metrics["memory_peak_bytes"]=max(x["memory_peak_bytes"] for x in selected)
                metrics["wins_b1_both"]=sum(x["qps_vs_b1_pct"]>0 and x["nvme_kib_q_vs_b1_pct"]<0 for x in selected)
                passes_baseline = (threads==32 and case in ("b2","b3")
                                   and metrics["qps_vs_b0_pct"]>=20 and metrics["nvme_kib_q_vs_b0_pct"]<=-20)
                passes_pack_only = (metrics["qps_vs_b1_pct"] > 0 and metrics["nvme_kib_q_vs_b1_pct"] < 0
                                    and metrics["wins_b1_both"] >= ceil(.8*args.rounds))
                summary.append(dict(
                    case=case,threads=threads,width=4,replicates=args.rounds,**metrics,
                    passes_20pct_read_and_throughput=passes_baseline,
                    passes_platform_gate=passes_baseline and passes_pack_only,
                ))
            write_csv(args.output/"summary.csv",summary)


if __name__=="__main__":
    main()
