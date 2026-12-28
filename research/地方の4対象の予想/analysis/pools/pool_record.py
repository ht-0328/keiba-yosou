"""1回の取得で届いたレコードのファイル。次の2つの形を、同じように読む（読むだけ。NV-Link は使わない）。

- 記録（.gz）: ``<開催日>/<種別>-<要求キー>-<取った時刻 HHMMSS>.gz``。中身は届いたレコードをそのまま並べたもの。
- NV-Link が手元に残したファイル（.rtd）と、その写し: ``<種別><要求キー>.rtd``。取った時刻は、ファイルの更新時刻。
"""

from __future__ import annotations

import gzip
from datetime import datetime
from pathlib import Path

import pool_paths  # noqa: F401
import raw_odds

END = b"\r\n"


class RecordFile:
    def __init__(self, path: Path) -> None:
        self.path = path
        if path.suffix == ".gz":
            self.dataspec, self.key, clock = path.stem.split("-")
            self.taken = datetime.strptime(path.parent.name + clock, "%Y%m%d%H%M%S")
        else:
            self.dataspec, self.key = path.stem[:4], path.stem[4:]
            self.taken = datetime.fromtimestamp(path.stat().st_mtime)

    def records(self) -> list[bytes]:
        """届いた順のレコード（どれも CRLF で終わる固定長）。"""
        if self.path.suffix != ".gz":
            return raw_odds.records(self.path)
        return [body + END for body in gzip.decompress(self.path.read_bytes()).split(END) if body]
