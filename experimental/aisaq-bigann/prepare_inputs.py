#!/usr/bin/env python3
"""Prepare the benchmark prefix, native Vamana inputs, and validated Starling mapping."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np


ROWS = 10_000_000
DIM = 128
DEGREE = 32
CODE_BYTES = 16
PAGE_BYTES = 4096
PAGE_NODES = 4
COHORTS = {"eval": (0, 1000), "calibration": (1000, 2000)}
PUBLIC_TRUTH = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/GT_10M/bigann-10M"
TRUTH_SHA256 = "80a4e35d5dc918e00e55f81e133e333e3b65f4de1426728c8a3ca93ac5ce74df"
QUERY_SHA256 = "eca755831fc9a8004e14886df48b81109a8ed3bfc6b632509c93c0460a30d552"


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def atomic_output(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
        try:
            yield file
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(data, path):
    with atomic_output(path) as file:
        file.write((json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def slice_vectors(source, target, start, end):
    with source.open("rb") as original, atomic_output(target) as result:
        rows, dim = struct.unpack("<II", original.read(8))
        require(dim == DIM and 0 <= start < end <= rows and source.stat().st_size == 8 + rows * dim,
                f"invalid 128D uint8 source or row range: {source}")
        original.seek(8 + start * dim)
        result.write(struct.pack("<II", end - start, dim))
        remaining = (end - start) * dim
        while remaining:
            chunk = original.read(min(8 << 20, remaining))
            require(bool(chunk), f"truncated source: {source}")
            result.write(chunk)
            remaining -= len(chunk)


def prepare_vectors(source, out):
    query_source = source / "query.u8bin"
    require(checksum(query_source) == QUERY_SHA256, "query file differs from the public BIGANN query cohort")
    vectors = out / "base.10m.u8bin"
    slice_vectors(source / "base.u8bin", vectors, 0, ROWS)
    truth = subprocess.check_output(["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "90",
                                     "--retry", "2", PUBLIC_TRUTH])
    require(hashlib.sha256(truth).hexdigest() == TRUTH_SHA256, "official 10M truth checksum mismatch")
    queries, depth = struct.unpack_from("<II", truth)
    require((queries, depth) == (10_000, 100) and len(truth) == 8 + queries * depth * 8,
            "invalid official truth shape")
    split = 8 + queries * depth * 4
    ids = np.frombuffer(truth, dtype="<u4", count=queries * depth, offset=8).reshape(queries, depth)
    distances = np.frombuffer(truth, dtype="<f4", offset=split).reshape(queries, depth)
    raw = np.memmap(vectors, mode="r", offset=8, dtype="u1", shape=(ROWS, DIM))
    query_rows = np.memmap(query_source, mode="r", offset=8, dtype="u1", shape=(queries, DIM))
    cohorts = {}
    for label, (start, end) in COHORTS.items():
        q_out = out / f"query.{label}.u8bin"
        gt_out = out / f"truth.{label}.bin"
        slice_vectors(query_source, q_out, start, end)
        cohort_ids, cohort_distances = ids[start:end], distances[start:end]
        require(np.all(cohort_ids < ROWS) and np.all(np.diff(cohort_distances, axis=1) >= 0)
                and np.all(np.sort(cohort_ids, axis=1)[:, 1:] != np.sort(cohort_ids, axis=1)[:, :-1]),
                f"invalid result rows from official truth for {label}")
        for row in range(start, end, 128):
            last = min(end, row + 128)
            delta = raw[ids[row:last]].astype(np.int32) - query_rows[row:last, None]
            require(np.array_equal((delta * delta).sum(axis=2), distances[row:last]),
                    f"official truth fails exact uint8 distance check at rows [{row}, {last})")
        with atomic_output(gt_out) as file:
            file.write(struct.pack("<II", end - start, depth))
            file.write(cohort_ids.tobytes())
            file.write(cohort_distances.tobytes())
        cohorts[label] = {"source_query_range": [start, end], "query_sha256": checksum(q_out),
                          "truth_sha256": checksum(gt_out), "verified_truth_rows": end - start,
                          "recall_at_10_cutoff_ties": int(np.count_nonzero(cohort_distances[:, 9] == cohort_distances[:, 10]))}
    write_json({"base_sha256": checksum(vectors), "base_source": str(source / "base.u8bin"),
                "base_public_url": "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin",
                "base_source_range": [0, ROWS], "query_source_sha256": QUERY_SHA256,
                "truth_source": PUBLIC_TRUTH, "truth_source_sha256": TRUTH_SHA256, "cohorts": cohorts},
               out / "vectors.json")


def native_file(prefix, suffix):
    return Path(str(prefix) + suffix)


def export_graph(out, prefix, memory_graph):
    disk = native_file(prefix, "_disk.index")
    with disk.open("rb") as file:
        fields = struct.unpack("<II9Q", file.read(80))
    size, slots = DIM + 4 * (DEGREE + 1), PAGE_BYTES // (DIM + 4 * (DEGREE + 1))
    entry = fields[4]
    pages = (ROWS + slots - 1) // slots
    expected_bytes = (1 + pages) * PAGE_BYTES
    require(fields == (9, 1, ROWS, DIM, entry, size, slots, 0, 0, 0, expected_bytes)
            and entry < ROWS and disk.stat().st_size == expected_bytes,
            "native index header differs from full-precision R32 uint8 disk layout")
    # Reconstruct the same graph row order, edge order and entry consumed by the builder.
    sectors = np.memmap(disk, mode="r", offset=PAGE_BYTES, dtype="u1", shape=(pages, PAGE_BYTES))
    vectors = np.memmap(out / "base.10m.u8bin", mode="r", offset=8, dtype="u1", shape=(ROWS, DIM))
    active = np.arange(DEGREE + 1)
    emitted = 0
    with atomic_output(memory_graph) as result:
        result.write(struct.pack("<QIIQ", 0, DEGREE, entry, 0))
        for begin in range(0, pages, 1024):
            nodes = sectors[begin:begin + 1024, :size * slots].reshape(-1, size)[:ROWS - emitted]
            require(np.array_equal(nodes[:, :DIM], vectors[emitted:emitted + len(nodes)]),
                    f"native graph changed vector identity near original ID {emitted}")
            edges = nodes[:, DIM:].view("<u4")
            degrees = edges[:, 0]
            require(np.all(degrees > 0) and np.all(degrees <= DEGREE), f"invalid degree near ID {emitted}")
            payload = edges[active[None, :] <= degrees[:, None]]
            require(np.all(payload < ROWS), f"invalid neighbor near original ID {emitted}")
            result.write(payload.tobytes())
            emitted += len(nodes)
        length = result.tell()
        result.seek(0)
        result.write(struct.pack("<Q", length))
    require(emitted == ROWS, "native graph row count mismatch")

    codes = native_file(prefix, "_pq_compressed.bin")
    with codes.open("rb") as file:
        require(struct.unpack("<II", file.read(8)) == (ROWS, CODE_BYTES)
                and codes.stat().st_size == 8 + ROWS * CODE_BYTES, "invalid native M16 code rows")
    pivots = native_file(prefix, "_pq_pivots.bin").read_bytes()
    offsets = struct.unpack_from("<II4Q", pivots)
    centroid_begin = 4096 + 8 + 256 * DIM * 4
    chunks_begin = centroid_begin + 8 + DIM * 4
    require(offsets == (4, 1, 4096, centroid_begin, chunks_begin, len(pivots)), "invalid native PQ offsets")
    sections = {"": (pivots[4096:centroid_begin], (256, DIM), "<f4"),
                "_centroid.bin": (pivots[centroid_begin:chunks_begin], (DIM, 1), "<f4"),
                "_chunk_offsets.bin": (pivots[chunks_begin:], (CODE_BYTES + 1, 1), "<u4"),
                "_rearrangement_perm.bin": (struct.pack("<II", DIM, 1) + np.arange(DIM, dtype="<u4").tobytes(),
                                             (DIM, 1), "<u4")}
    for suffix, (content, (n, d), dtype) in sections.items():
        require(len(content) == 8 + n * d * 4 and struct.unpack_from("<II", content) == (n, d),
                f"invalid native PQ shape in {suffix or 'pivots'}")
        values = np.frombuffer(content, dtype=dtype, offset=8)
        require(np.isfinite(values).all(), f"invalid native PQ values in {suffix or 'pivots'}")
        if suffix == "_chunk_offsets.bin":
            require(np.array_equal(values, np.arange(0, DIM + 1, DIM // CODE_BYTES)), "expected M16 x 8D chunks")
        with atomic_output(out / f"pivots.bin{suffix}") as file:
            file.write(content)


def finish(out, prefix, memory_graph, partition, builder, partitioner):
    with partition.open("rb") as file:
        capacity, pages, rows = struct.unpack("<QQQ", file.read(24))
    require((capacity, pages, rows) == (PAGE_NODES, ROWS // PAGE_NODES, ROWS), "wrong Starling partition shape")
    inverse_offset = 24 + pages * (1 + capacity) * 4
    require(partition.stat().st_size == inverse_offset + rows * 4, "wrong Starling partition length")
    page_order = np.memmap(partition, mode="r", offset=24, dtype="<u4", shape=(pages, 1 + capacity))
    inverse = np.memmap(partition, mode="r", offset=inverse_offset, dtype="<u4", shape=(rows,))
    require(np.all(page_order[:, 0] == capacity) and np.all(page_order[:, 1:] < rows), "invalid Starling page members")
    for start in range(0, pages, 65_536):
        group = page_order[start:start + 65_536, 1:]
        expected = np.arange(start, start + len(group), dtype=np.uint32)
        require(np.all(inverse[group] == expected[:, None]), f"Starling reverse map inconsistent near page {start}")
    require(np.array_equal(np.sort(page_order[:, 1:], axis=None), np.arange(rows, dtype=np.uint32)),
            "Starling page order is not an exact permutation of original IDs")
    with partition.open("rb") as source, atomic_output(out / "starling.p4") as result:
        shutil.copyfileobj(source, result, 8 << 20)
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "ready.json")
    files += [native_file(prefix, suffix) for suffix in ("_disk.index", "_pq_compressed.bin", "_pq_pivots.bin")]
    files += [memory_graph]
    write_json({"dataset": "BIGANN-10M", "dimension": DIM, "rows": ROWS, "distance": "squared L2",
                "dtype": "uint8", "degree": DEGREE, "build_l": 100, "pq_code_bytes": CODE_BYTES,
                "starling_page_nodes": PAGE_NODES, "starling_pages": pages, "starling_ldg_rounds": 1,
                "starling_parent": "17dc3e8a011533a62374445f53963e951b72883a",
                "starling_ldg_revision": "ee8c04d2dbca4306636578f37992ee5c4c8f429f",
                "builder": {"path": str(builder), "sha256": checksum(builder)},
                "partitioner": {"path": str(partitioner), "sha256": checksum(partitioner)},
                "files": {path.name: {"path": str(path), "bytes": path.stat().st_size, "sha256": checksum(path)}
                          for path in files}}, out / "ready.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, arguments, function in (
        ("vectors", ("source", "out"), prepare_vectors),
        ("graph", ("out", "prefix", "memory_graph"), export_graph),
        ("finish", ("out", "prefix", "memory_graph", "partition", "builder", "partitioner"), finish),
    ):
        step = commands.add_parser(name)
        for argument in arguments:
            step.add_argument(argument, type=Path)
        step.set_defaults(function=function)
    args = vars(parser.parse_args())
    args.pop("command")
    args.pop("function")(**args)


if __name__ == "__main__":
    main()
