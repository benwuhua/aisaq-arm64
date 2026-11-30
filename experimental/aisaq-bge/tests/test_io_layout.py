import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.io_layout import PAGE, reorder


class StarlingRemap(unittest.TestCase):
    def test_edges_return_ids_codes_and_cache_follow_permutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph, gp, hot = (root / n for n in ("graph", "gp", "hot"))
            header = bytearray(PAGE)
            struct.pack_into("<8sIIQQQ", header, 0, b"BGELAY02", 64, 0, 4, 2, 0)
            with graph.open("wb") as f:
                f.write(header)
                for old in range(4):
                    record = bytearray(PAGE)
                    record[:5] = old.to_bytes(5, "little")
                    record[5:8] = bytes((0x4B, 1, 64))
                    record[1040:1045] = ((old + 1) % 4).to_bytes(5, "little")
                    record[1200:1264] = bytes([17 + old]) * 64
                    f.write(record)
            # Two blocks store [2,0] and [3,1]. The final array maps original IDs to blocks.
            gp.write_bytes(struct.pack("<3Q10I", 2, 2, 4, 2, 2, 0, 2, 3, 1, 0, 1, 0, 1))
            hot.write_bytes(struct.pack("<2I", 1, 2))
            arg = SimpleNamespace(
                source=graph, partition=gp, hot=hot, output=root / "packed"
            )
            reorder(arg)
            packed = arg.output.read_bytes()
            self.assertEqual(packed[:8], b"BGELAY03")
            self.assertEqual(struct.unpack_from("<Q", packed, 24)[0], 0)
            self.assertEqual(
                np.fromfile(str(arg.output) + ".hot", dtype="<u4").tolist(), [3, 0]
            )
            permutation = [2, 0, 3, 1]
            for new, old in enumerate(permutation):
                page = packed[(new + 1) * PAGE : (new + 2) * PAGE]
                self.assertEqual(int.from_bytes(page[:5], "little"), new)
                self.assertEqual(int.from_bytes(page[-5:], "little"), old)
                self.assertEqual(
                    int.from_bytes(page[1040:1045], "little"),
                    permutation.index((old + 1) % 4),
                )
                self.assertEqual(page[1200:1264], bytes([17 + old]) * 64)
            with self.assertRaises(ValueError):
                reorder(arg)
            bad = bytearray(gp.read_bytes())
            struct.pack_into("<I", bad, 32, 2)
            gp.write_bytes(bad)
            arg.output = root / "bad"
            with self.assertRaises(ValueError):
                reorder(arg)
            self.assertFalse(arg.output.exists())
            self.assertFalse(Path(str(arg.output) + ".hot").exists())


if __name__ == "__main__":
    unittest.main()
