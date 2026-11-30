"""Offline adapters for the 4 KiB layout experiments. Input arrays are little-endian."""

import argparse
import os
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


PAGE = 4096


def check(ok, message):
    if not ok:
        raise ValueError(message)


def matrix(path, dtype, offset, shape):
    check(
        path.stat().st_size == offset + int(np.prod(shape)) * np.dtype(dtype).itemsize,
        f"invalid size: {path}",
    )
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)


def header(path):
    with path.open("rb") as source:
        return source.read(PAGE)


def ids40(dst, ids):
    dst[:, :, :4] = (
        np.ascontiguousarray(ids, dtype="<u4").view("u1").reshape(*ids.shape, 4)
    )
    dst[:, :, 4] = 0


def reorder(a):
    h = bytearray(header(a.source))
    check(
        len(h) == PAGE
        and h[:8] == b"BGELAY02"
        and struct.unpack_from("<I", h, 8)[0] == 64
        and struct.unpack_from("<Q", h, 32)[0] == 0,
        "expected zero-based SQ64 source",
    )
    n, entry = struct.unpack_from("<QQ", h, 16)
    check(0 < n <= 2**32 - 1 and entry < n, "partition format requires 32-bit node IDs")
    c, parts, count = struct.unpack_from("<3Q", header(a.partition))
    check(count == n and c in (2, 4) and n == parts * c, "wrong partition size")
    raw = matrix(a.partition, "<u4", 24, (parts * (c + 1) + n,))
    grouped = raw[: parts * (c + 1)].reshape(parts, c + 1)
    check(np.all(grouped[:, 0] == c), "partition contains a short block")
    original = np.ascontiguousarray(grouped[:, 1:].reshape(-1))
    check(
        np.all(original < n) and np.unique(original).size == n,
        "partition is not a permutation",
    )
    physical = np.empty(n, dtype="<u4")
    physical[original] = np.arange(n, dtype="<u4")
    check(
        np.array_equal(physical // c, raw[-n:]), "partition reverse table inconsistent"
    )
    hot = np.fromfile(a.hot, dtype="<u4")
    check(
        a.hot.stat().st_size % 4 == 0
        and 0 < len(hot) <= 4080
        and np.all(hot < n)
        and np.unique(hot).size == len(hot),
        "bad hot id list",
    )
    src = matrix(a.source, "u1", PAGE, (n, PAGE))
    h[:8] = b"BGELAY03"
    struct.pack_into("<I", h, 12, 32)
    struct.pack_into("<Q", h, 24, int(physical[entry]))
    struct.pack_into("<I", h, 40, 1)
    hot_path = Path(str(a.output) + ".hot")
    check(not a.output.exists() and not hot_path.exists(), "output exists")
    with TemporaryDirectory(prefix=".io-layout-", dir=a.output.parent) as work:
        tmp = Path(work) / "graph"
        with tmp.open("xb", buffering=8 << 20) as out:
            out.write(h)
            for start in range(0, n, 8192):
                old = original[start : start + 8192]
                pages = src[old].copy()
                k = len(old)
                check(
                    np.array_equal(pages[:, :4].copy().view("<u4").ravel(), old)
                    and np.all(pages[:, 4] == 0)
                    and np.all(pages[:, 5] == 0x4B)
                    and np.all(pages[:, 6] <= 32)
                    and np.all(pages[:, 7] == 64),
                    "wrong source record",
                )
                ids40(
                    pages[:, :5].reshape(k, 1, 5),
                    np.arange(start, start + k, dtype="<u4")[:, None],
                )
                ids40(pages[:, -5:].reshape(k, 1, 5), old[:, None])
                slots = pages[:, 1040:1200].reshape(k, 32, 5)
                old_edges = slots[:, :, :4].copy().view("<u4").reshape(k, 32)
                valid = np.arange(32)[None, :] < pages[:, 6, None]
                check(
                    np.all(slots[:, :, 4] == 0) and np.all(old_edges[valid] < n),
                    "bad graph edge",
                )
                ids40(
                    slots, np.where(valid, physical[np.where(valid, old_edges, 0)], 0)
                )
                out.write(pages.tobytes())
            out.flush()
            os.fsync(out.fileno())
        hot_tmp = Path(work) / "hot"
        with hot_tmp.open("xb") as dst:
            dst.write(physical[hot].tobytes())
            dst.flush()
            os.fsync(dst.fileno())
        # Readers can open the graph only after its matching hot-ID table is present.
        os.link(hot_tmp, hot_path)
        try:
            os.link(tmp, a.output)
        except OSError:
            hot_path.unlink()
            raise


def dino_inputs(a):
    a.output.mkdir(exist_ok=True)
    piv = a.pivots.read_bytes()
    check(struct.unpack_from("<II", piv) == (4, 1), "unknown PQ pivots")
    v, cen, ch, end = struct.unpack_from("<4Q", piv, 8)
    check(
        end == len(piv)
        and struct.unpack_from("<II", piv, v) == (256, 1024)
        and struct.unpack_from("<II", piv, ch) == (65, 1),
        "invalid PQ geometry",
    )
    name = str(a.output / "ann_pq_pivots.bin")
    for suffix, buf in (
        ("", piv[v:cen]),
        ("_centroid.bin", piv[cen:ch]),
        ("_chunk_offsets.bin", piv[ch:end]),
        (
            "_rearrangement_perm.bin",
            struct.pack("<II", 1024, 1) + np.arange(1024, dtype="<u4").tobytes(),
        ),
    ):
        Path(name + suffix).write_bytes(buf)
    q, d = struct.unpack_from("<II", header(a.queries))
    data = matrix(a.queries, "u1", 8, (q, d))
    with (a.output / "query.fbin").open("wb") as f:
        f.write(struct.pack("<II", q, d))
        f.write(data.astype("<f4").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    for name, func, fields in (
        ("reorder", reorder, ["source", "partition", "hot", "output"]),
        ("dino-inputs", dino_inputs, ["pivots", "queries", "output"]),
    ):
        sub = commands.add_parser(name)
        for field in fields:
            sub.add_argument(field, type=Path)
        sub.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)
