"""Spool format, truncation handling, and temp-file lifetime."""

from __future__ import annotations

import os
import unittest

from columnar.model import RowPos, ScoredPos
from columnar.spool import (
    RunReader,
    SpoolArea,
    decode_record,
    encode_record,
    read_all_records,
)


def record(row: int, keys=(1, "hello", None, 3.5)) -> ScoredPos:
    return ScoredPos(RowPos(2, 3, row, 7), tuple(keys))


class CodecTestCase(unittest.TestCase):
    def test_roundtrip_common_values(self):
        cases = [
            (None, True, False),
            (-(2**63), 2**63 - 1, 0),
            (1.5, -0.0, float("inf")),
            ("", "héllo", "x" * 1000),
            (b"", b"\x00\xff", b"bytes"),
            ((1, 2, 3), frozenset({1, 2})),
        ]
        for keys in cases:
            with self.subTest(keys=keys):
                decoded = decode_record(encode_record(RowPos(9, 8, 7, 6), keys)[4:])
                self.assertEqual(decoded.pos, RowPos(9, 8, 7, 6))
                self.assertEqual(decoded.keys, keys)

    def test_encode_is_deterministic(self):
        self.assertEqual(encode_record(RowPos(1, 2, 3, 4), (5,)), encode_record(RowPos(1, 2, 3, 4), (5,)))

    def test_truncated_record_is_rejected(self):
        blob = encode_record(RowPos(1, 2, 3, 4), (5, "abc"))
        from columnar.spool import CorruptRecord

        with self.assertRaises(CorruptRecord):
            decode_record(blob[4:-3])


class RunFileTestCase(unittest.TestCase):
    def test_write_then_read(self):
        area = SpoolArea()
        try:
            writer = area.new_run()
            expected = [record(i) for i in range(10)]
            for item in expected:
                writer.write(item)
            writer.finalize()
            reader = RunReader(writer.path, records_written=10)
            got = []
            while True:
                item = reader.read_next()
                if item is None:
                    break
                got.append(item)
            reader.close()
            self.assertEqual(got, expected)
            self.assertEqual(reader.bytes_read, writer.bytes_written)
            self.assertEqual(reader.records_read, 10)
            self.assertFalse(reader.truncated)
        finally:
            area.cleanup()

    def test_truncated_tail_keeps_intact_prefix(self):
        area = SpoolArea()
        try:
            writer = area.new_run()
            for i in range(6):
                writer.write(record(i))
            writer.finalize()
            path = writer.path
        finally:
            pass
        size = os.path.getsize(path)
        with open(path, "r+b") as handle:
            handle.truncate(size - 3)
        records, truncated = read_all_records(path)
        self.assertTrue(truncated)
        self.assertEqual(len(records), 5)
        area.cleanup()

    def test_reader_flags_truncation_against_manifest(self):
        area = SpoolArea()
        try:
            writer = area.new_run()
            for i in range(3):
                writer.write(record(i))
            writer.finalize()
            os.truncate(writer.path, os.path.getsize(writer.path) - 5)
            reader = RunReader(writer.path, records_written=3)
            count = 0
            while reader.read_next() is not None:
                count += 1
            reader.close()
            self.assertEqual(count, 2)
            self.assertTrue(reader.truncated)
        finally:
            area.cleanup()


class SpoolAreaTestCase(unittest.TestCase):
    def test_files_are_private_and_removed(self):
        area = SpoolArea()
        writer = area.new_run()
        writer.write(record(1))
        writer.finalize()
        directory = area.dir
        self.assertTrue(os.path.isdir(directory))
        self.assertEqual(area.file_count(), 1)
        self.assertTrue(os.path.basename(directory).startswith("columnar-query-"))
        area.cleanup()
        self.assertFalse(os.path.exists(directory))
        self.assertTrue(area.removed)
        self.assertEqual(area.file_count(), 0)

    def test_cleanup_without_spill(self):
        area = SpoolArea()
        area.cleanup()
        self.assertTrue(area.removed)
        self.assertEqual(area.files(), [])

    def test_named_spool_dir(self):
        import tempfile

        with tempfile.TemporaryDirectory() as base:
            area = SpoolArea(directory=base)
            writer = area.new_run()
            writer.write(record(1))
            writer.finalize()
            self.assertTrue(area.dir.startswith(base))
            area.cleanup()
            self.assertTrue(os.path.isdir(base))  # only the private subdir goes
            self.assertEqual(os.listdir(base), [])

    def test_abort_removes_partial_run(self):
        area = SpoolArea()
        writer = area.new_run()
        writer.write(record(1))
        writer.abort()
        self.assertEqual(area.file_count(), 0)
        area.cleanup()


if __name__ == "__main__":
    unittest.main()
