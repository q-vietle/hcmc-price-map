"""Tiny parquet read/write helpers using pyarrow directly (no pandas).

pandas was tried first but its compiled tslibs extension is blocked by
this machine's Application Control policy; pyarrow's own compiled
extensions load fine, and it's all these scripts actually need --
writing/reading lists of flat dicts.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def write_records(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, path)


def read_records(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()
