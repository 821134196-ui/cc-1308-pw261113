"""Spooling of ``(position, narrow sort keys)`` records to temporary files.

Only physical row positions and the narrow ORDER BY key values are written.
Payload ("big") columns are never spooled, so a run file stays small no matter
how wide the payload is.

Record wire format (little endian, unpickled by our own decoder)::

    <u32 payload_len>
    <u16 n_keys><encoded key 0>...<encoded key n-1>
    <i64 segment_id><i64 generation><i64 row><i64 version>

A truncation in the middle of a record (simulated crash / full disk) is
detected and reported instead of raising: the valid prefix is still usable.
"""

from __future__ import annotations

import os
import pickle
import shutil
import struct
import tempfile
import time
from dataclasses import dataclass
from typing import Callable, Iterable

from .errors import ColumnarConfigError
from .model import RowPos, ScoredPos

_U32 = struct.Struct("<I")
_U16 = struct.Struct("<H")
_POS = struct.Struct("<4q")
_MAX_RECORD = 64 * 1024 * 1024


# --------------------------------------------------------------------------
# value codec (only narrow sort keys pass through here)
# --------------------------------------------------------------------------


def _encode_value(value) -> bytes:
    if value is None:
        return b"N"
    if isinstance(value, bool):
        return b"T" if value else b"F"
    if isinstance(value, int) and -(2**63) <= value < 2**63:
        return b"i" + struct.pack("<q", value)
    if isinstance(value, float):
        return b"d" + struct.pack("<d", value)
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return b"s" + _U32.pack(len(raw)) + raw
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        return b"b" + _U32.pack(len(raw)) + raw
    raw = pickle.dumps(value, protocol=4)
    return b"p" + _U32.pack(len(raw)) + raw


class CorruptRecord(ValueError):
    pass


def _decode_value(data: bytes, offset: int) -> tuple[object, int]:
    if offset >= len(data):
        raise CorruptRecord("missing value tag")
    tag = data[offset : offset + 1]
    offset += 1
    if tag == b"N":
        return None, offset
    if tag == b"T":
        return True, offset
    if tag == b"F":
        return False, offset
    if tag in (b"i", b"d"):
        width = 8
        if offset + width > len(data):
            raise CorruptRecord("short numeric value")
        if tag == b"i":
            return struct.unpack_from("<q", data, offset)[0], offset + width
        return struct.unpack_from("<d", data, offset)[0], offset + width
    if tag in (b"s", b"b", b"p"):
        if offset + 4 > len(data):
            raise CorruptRecord("short length prefix")
        length = _U32.unpack_from(data, offset)[0]
        offset += 4
        if offset + length > len(data):
            raise CorruptRecord("short blob value")
        raw = data[offset : offset + length]
        offset += length
        if tag == b"s":
            return raw.decode("utf-8"), offset
        if tag == b"b":
            return raw, offset
        return pickle.loads(raw), offset
    raise CorruptRecord(f"unknown value tag {tag!r}")


def encode_record(pos: RowPos, keys: Iterable[object]) -> bytes:
    keys = tuple(keys)
    body = bytearray()
    body += _U16.pack(len(keys))
    for key in keys:
        body += _encode_value(key)
    body += _POS.pack(pos.segment_id, pos.generation, pos.row, pos.version)
    return _U32.pack(len(body)) + bytes(body)


def decode_record(payload: bytes) -> ScoredPos:
    if len(payload) < _U16.size + _POS.size:
        raise CorruptRecord("record too short")
    n_keys = _U16.unpack_from(payload, 0)[0]
    offset = _U16.size
    keys = []
    for _ in range(n_keys):
        value, offset = _decode_value(payload, offset)
        keys.append(value)
    pos_len = _POS.size
    if offset + pos_len != len(payload):
        raise CorruptRecord("record length mismatch")
    seg_id, gen, row, version = _POS.unpack_from(payload, offset)
    return ScoredPos(RowPos(seg_id, gen, row, version), tuple(keys))


@dataclass(frozen=True, slots=True)
class SpoolStats:
    records_written: int
    bytes_written: int
    records_read: int
    bytes_read: int
    runs_created: int


# --------------------------------------------------------------------------
# writer / reader
# --------------------------------------------------------------------------


class RunWriter:
    """Append sorted records to one run file."""

    def __init__(self, path: str, on_write: Callable[[int], None] | None = None):
        self.path = path
        self.records = 0
        self.bytes_written = 0
        self._on_write = on_write
        self._file = open(path, "wb", buffering=0)
        self.closed = False

    def write(self, scored: ScoredPos) -> None:
        if self.closed:
            raise ValueError("run writer is closed")
        blob = encode_record(scored.pos, scored.keys)
        self._file.write(blob)
        self.records += 1
        self.bytes_written += len(blob)
        if self._on_write:
            self._on_write(len(blob))

    def finalize(self, fsync: bool = False) -> None:
        """Flush and close the file.  The path remains readable."""
        if self.closed:
            raise ValueError("run writer is closed")
        self._file.flush()
        if fsync:
            os.fsync(self._file.fileno())
        self._file.close()
        self.closed = True

    def abort(self) -> None:
        if not self.closed:
            self._file.close()
            self.closed = True
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class RunReader:
    """Sequential record reader with one-record lookahead and truncation guard.

    The reader only ever holds the current and next record, so ``k`` runs
    consume ``O(k)`` memory regardless of run length.
    """

    def __init__(self, path: str, records_written: int | None = None):
        self.path = path
        self.records_read = 0
        self.bytes_read = 0
        self.truncated = False
        self._records_written = records_written
        self._file = open(path, "rb", buffering=0)
        self._current: ScoredPos | None = None
        self._closed = False
        self._read_next()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def has_more(self) -> bool:
        return self._current is not None

    def _read_next(self) -> None:
        header = self._file.read(_U32.size)
        if not header:
            self._current = None
            if self._records_written is not None and self.records_read < self._records_written:
                # Manifest said more records existed but the file ended early.
                self.truncated = True
            return
        self.bytes_read += len(header)
        if len(header) < _U32.size:
            self.truncated = True
            self._current = None
            return
        length = _U32.unpack(header)[0]
        if length > _MAX_RECORD:
            self.truncated = True
            self._current = None
            return
        payload = self._file.read(length)
        self.bytes_read += len(payload)
        if len(payload) < length:
            self.truncated = True
            self._current = None
            return
        try:
            record = decode_record(payload)
        except CorruptRecord:
            self.truncated = True
            self._current = None
            return
        self.records_read += 1
        self._current = record

    def read_next(self) -> ScoredPos | None:
        """Return the current record and advance the lookahead."""
        record = self._current
        if record is not None and not self._closed:
            self._read_next()
        return record

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._file.close()

    def __enter__(self) -> "RunReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_all_records(path: str) -> tuple[list[ScoredPos], bool]:
    """Recovery helper: read every intact record; flag a truncated tail."""
    reader = RunReader(path)
    records = []
    try:
        while True:
            record = reader.read_next()
            if record is None:
                break
            records.append(record)
        return records, reader.truncated
    finally:
        reader.close()


# --------------------------------------------------------------------------
# temp directory management
# --------------------------------------------------------------------------


class SpoolArea:
    """Owns a private temp subdirectory for one query's run files."""

    def __init__(self, directory: str | None = None, prefix: str = "columnar-query-"):
        self._base = directory or tempfile.gettempdir()
        self._prefix = prefix
        self._counter = 0
        self._files: list[str] = []
        self.dir: str | None = None
        self._removed = False

    def _ensure(self) -> str:
        if self.dir is None:
            os.makedirs(self._base, exist_ok=True)
            self.dir = tempfile.mkdtemp(prefix=self._prefix, dir=self._base)
        return self.dir

    def new_run(self, on_write: Callable[[int], None] | None = None) -> RunWriter:
        if self._removed:
            raise ColumnarConfigError("spool area was already cleaned up")
        directory = self._ensure()
        path = os.path.join(directory, f"run-{self._counter:04d}.spool")
        self._counter += 1
        self._files.append(path)
        return RunWriter(path, on_write=on_write)

    def files(self) -> list[str]:
        if self.dir is None or not os.path.isdir(self.dir):
            return []
        return sorted(
            os.path.join(self.dir, name) for name in os.listdir(self.dir)
        )

    def file_count(self) -> int:
        return len(self.files())

    def cleanup(self) -> None:
        if not self._removed:
            if self.dir is not None:
                shutil.rmtree(self.dir, ignore_errors=True)
            self._removed = True

    @property
    def removed(self) -> bool:
        return self._removed

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<SpoolArea dir={self.dir!r} files={self.file_count()}>"


def now() -> float:
    return time.perf_counter()
