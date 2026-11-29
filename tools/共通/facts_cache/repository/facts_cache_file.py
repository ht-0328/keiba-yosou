"""事実表の写し（前の日までの行）を Parquet のファイルに読み書きする。"""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from 共通.facts_cache.facts_cache_stamp import FactsCacheStamp

#: 写しのファイルの拡張子。
SUFFIX = ".parquet"


class FactsCacheFile:
    """``<folder>/<元DB のファイル名の幹>-<日>.parquet``。見出し（``FactsCacheStamp``）は Parquet の付帯情報に入れる。

    書くときは別の名前に書いてから置き換えるので、読む側が書きかけのファイルを読むことはない。置き換えられなかったとき
    （ほかのプロセスが読んでいる最中など）は書かずに諦める（次に作り直したときに書く）。同じ元DB のほかの日の写しは、書いたあとに消す。
    """

    def __init__(self, folder: Path) -> None:
        self._folder = Path(folder)

    def path(self, db_path: Path, day: str) -> Path:
        return self._folder / f"{db_path.stem}-{day}{SUFFIX}"

    def read(self, path: Path, stamp: FactsCacheStamp) -> pa.Table | None:
        """見出しが ``stamp`` と同じ写しの行。ファイルが無いか、見出しが違えば None。"""
        if not path.is_file():
            return None
        try:
            if FactsCacheStamp.from_metadata(pq.read_schema(path).metadata) != stamp:
                return None
            return pq.read_table(path)
        except (OSError, pa.ArrowException):
            return None

    def write(self, path: Path, table: pa.Table, stamp: FactsCacheStamp) -> bool:
        """書けたら True。書いたら、同じ元DB のほかの日の写しを消す。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
        try:
            pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}), **stamp.to_metadata()}), draft)
            os.replace(draft, path)
        except OSError:
            draft.unlink(missing_ok=True)
            return False
        self._remove_other_days(path)
        return True

    def _remove_other_days(self, path: Path) -> None:
        """ファイル名の日の部分（``-YYYY-MM-DD``）だけが違う写しを消す。"""
        db_stem = path.stem.rsplit("-", 3)[0]
        others = [other for other in self._folder.glob(f"{db_stem}-????-??-??{SUFFIX}") if other != path]
        for other in others:
            self._remove(other)

    @staticmethod
    def _remove(path: Path) -> None:
        """消せなければ（Windows で、ほかのプロセスが開いている）そのままにして、次に書いたときに消す。"""
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
