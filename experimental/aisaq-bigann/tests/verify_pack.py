"""Independently check BIGLAY01 payloads, original/physical IDs and hot-page masks."""

import argparse
from contextlib import ExitStack
import mmap
from pathlib import Path
import random
import struct
import subprocess


PAGE = 4096
SLOT = 1024
MAX_HOT = 4080


def create_fixture(root, packer):
    root.mkdir()
    rows, entry = 16403, 16387
    graph, codes, parts = (root / name for name in ("source.index", "codes.bin", "ldg.p4"))
    cluster = list(range(rows))
    random.Random(42).shuffle(cluster)
    page_of = [0] * rows
    for physical, orig in enumerate(cluster):
        page_of[orig] = physical // 4
    with parts.open("wb") as file:
        file.write(struct.pack("<QQQ", 4, (rows + 3) // 4, rows))
        for first in range(0, rows, 4):
            page = cluster[first:first + 4]
            file.write(struct.pack(f"<{len(page) + 1}I", len(page), *page))
        file.write(struct.pack(f"<{rows}I", *page_of))

    native_pages = (rows + 14) // 15
    with graph.open("wb") as file:
        header = bytearray(PAGE)
        struct.pack_into("<II9Q", header, 0, 9, 1, rows, 128, entry, 260, 15, 0, 0, 0, (native_pages + 1) * PAGE)
        file.write(header)
        for first in range(0, rows, 15):
            page = bytearray(PAGE)
            for slot, orig in enumerate(range(first, min(rows, first + 15))):
                degree = orig % 33
                offset = slot * 260
                vector = bytes((orig * 17 + i * 37 + (orig >> 6)) % 256 for i in range(128))
                page[offset:offset + 128] = vector
                edges = [(orig * 7 + j * 101 + 3) % rows for j in range(degree)]
                struct.pack_into(f"<{degree + 1}I", page, offset + 128, degree, *edges)
            file.write(page)
    with codes.open("wb") as file:
        file.write(struct.pack("<II", rows, 16))
        file.write(b"".join(bytes((orig * 13 + i * 19) % 256 for i in range(16)) for orig in range(rows)))
    output = root / "packed"
    cmd = [str(packer), str(graph), str(codes), str(parts), str(output)]
    subprocess.run(cmd, check=True)
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode == 1 and "output path already exists" in again.stderr
    truncated = root / "bad.p4"
    truncated.write_bytes(parts.read_bytes()[:-4])
    corrupt = subprocess.run([str(packer), str(graph), str(codes), str(truncated), str(root / "reject")],
                             capture_output=True, text=True)
    assert corrupt.returncode == 1 and "incompatible Starling partition header" in corrupt.stderr
    return graph, codes, parts, output


def verify(graph, pq, partition, layouts, limit):
    with ExitStack() as stack:
        def mapped(path):
            file = stack.enter_context(path.open("rb"))
            return stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))

        native, codes, ldg = (mapped(path) for path in (graph, pq, partition))
        rows, _, entry = struct.unpack_from("<QQQ", native, 8)
        _, partition_pages, _ = struct.unpack_from("<QQQ", ldg)
        reverse_offset = 24 + 4 * (partition_pages + rows)
        assert struct.unpack_from("<II", codes) == (rows, 16)

        def cluster_page(page):
            offset = 24 + 20 * page
            count, = struct.unpack_from("<I", ldg, offset)
            return struct.unpack_from(f"<{count}I", ldg, offset + 4)

        def reordered(orig):
            page, = struct.unpack_from("<I", ldg, reverse_offset + 4 * orig)
            return 4 * page + cluster_page(page).index(orig)

        def code(orig):
            return codes[8 + orig * 16:8 + (orig + 1) * 16]

        def disk_record(phys, per_page):
            return (1 + phys // per_page) * PAGE + phys % per_page * SLOT

        def read_hot(packed, path, per_page, total_pages):
            result, seen = set(), set()
            for page, mask in struct.iter_unpack("<QQ", path.read_bytes()):
                assert page < total_pages and page not in seen and 0 < mask < 1 << per_page
                seen.add(page)
                for slot in range(per_page):
                    if mask & (1 << slot):
                        phys = per_page * page + slot
                        assert phys < rows
                        orig, = struct.unpack_from("<Q", packed, disk_record(phys, per_page))
                        assert orig < rows and orig not in result
                        result.add(orig)
            return result, seen

        if limit and limit < rows:
            probes = sorted(set(random.Random(213).sample(range(rows), limit) + [0, entry, rows - 1]))
        else:
            probes = range(rows)
        hot_sets = {}
        for label, per_page in (("b0", 1), ("b1", 4), ("b2", 4)):
            packed = mapped(layouts / f"{label}.biglay")
            phys = reordered if label == "b2" else lambda orig: orig
            pages = (rows + per_page - 1) // per_page
            assert len(packed) == PAGE * (pages + 1)
            assert struct.unpack_from("<8s3Q5I", packed) == (b"BIGLAY01", rows, pages, phys(entry), 128, 32, 16, per_page, SLOT)
            assert packed[64:80] == code(entry)
            for orig in probes:
                offset = (1 + orig // 15) * PAGE + 260 * (orig % 15)
                degree, = struct.unpack_from("<I", native, offset + 128)
                neighbors = struct.unpack_from(f"<{degree}I", native, offset + 132)
                start = disk_record(phys(orig), per_page)
                assert struct.unpack_from("<QH", packed, start) == (orig, degree)
                assert packed[start + 16:start + 144] == native[offset:offset + 128]
                for j, node in enumerate(neighbors):
                    a = start + 144 + j * 5
                    b = start + 304 + j * 16
                    assert int.from_bytes(packed[a:a + 5], "little") == phys(node)
                    assert packed[b:b + 16] == code(node)
            for empty in range(rows, pages * per_page):
                assert struct.unpack_from("<Q", packed, disk_record(empty, per_page))[0] == 2**64 - 1
            hot_sets[label], hot_pages = read_hot(packed, layouts / f"{label}.hot", per_page, pages)
            assert len(hot_pages) == min(pages, MAX_HOT)
            assert len(hot_sets[label]) == sum(min(per_page, rows - per_page * page) for page in hot_pages)
            if label == "b1":
                hot_sets["b1-equal"], hot_pages = read_hot(packed, layouts / "b1-equal.hot", per_page, pages)
                assert hot_sets["b1-equal"] == hot_sets["b0"]
                assert len(hot_pages) <= MAX_HOT
            print(f"BIGANN_PACK_CHECK group={label} rows_checked={len(probes)} payload_exact=true hot_masks_valid=true")
        if not limit:
            indegree = [0] * rows
            for orig in range(rows):
                offset = (1 + orig // 15) * PAGE + 260 * (orig % 15)
                degree, = struct.unpack_from("<I", native, offset + 128)
                for neighbor in struct.unpack_from(f"<{degree}I", native, offset + 132):
                    indegree[neighbor] += 1
            rank = sorted(range(rows), key=lambda orig: (-indegree[orig], orig))
            for label, per_page in (("b0", 1), ("b1", 4), ("b2", 4)):
                phys = reordered if label == "b2" else lambda orig: orig
                selected = list(dict.fromkeys(phys(orig) // per_page for orig in rank))[:MAX_HOT]
                eligible = {orig for page in selected for orig in
                            (cluster_page(page) if label == "b2" else
                             range(page * per_page, min(rows, (page + 1) * per_page)))}
                assert hot_sets[label] == eligible
            print("BIGANN_PACK_CHECK hot_rank=indegree_desc_then_original_id_asc exact=true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--packer", type=Path)
    parser.add_argument("--sample", type=int, default=4096)
    args = parser.parse_args()
    if args.fixture and args.packer and not args.inputs:
        verify(*create_fixture(args.fixture, args.packer), 0)
    elif len(args.inputs) == 4 and not args.fixture and not args.packer and args.sample > 0:
        verify(*args.inputs, args.sample)
    else:
        parser.error("pass --fixture and --packer, or pass graph, codes, partition and layouts")


if __name__ == "__main__":
    main()
