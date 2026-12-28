"""その日のレースの発走時刻と、馬番 → 枠番。

記録にある出馬表（0B15 の .gz）の最後のものを使う（発走時刻の変更が入っている）。記録の無い日は、研究の表（races・entries）か、並行記録の作業の表を使う。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

import pool_paths  # noqa: F401
import base
import common
from pool_shelf import RecordShelf

CARD = "0B15"
#: レースの表（races・entries・payouts）の置き場。研究の表と、毎晩新しい日まで伸びる並行記録の作業の表。
FOLDERS = (base.PROJECT / "reports" / "地方の4対象の予想" / "data", common.PARALLEL_WORK / "data")
#: 出馬表のレコードの中の位置（0 から数える）。
RACE_KEY, POST = slice(11, 27), slice(873, 877)
FRAME, HORSE_NO = slice(27, 28), slice(28, 30)


class RaceCards:
    def __init__(self, shelf: RecordShelf, tables: Sequence[Path] = FOLDERS) -> None:
        self._shelf, self._tables = shelf, tables
        self._posts: dict[str, dict[str, int]] = {}
        self._frames: dict[str, dict[str, dict[int, int]]] = {}

    def races(self, day: str) -> dict[str, int]:
        """その開催日（YYYYMMDD）の レース → 発走時刻（0 時からの分）。発走の早い順。"""
        self._load(day)
        return self._posts[day]

    def frames(self, race_id: str) -> dict[int, int]:
        """馬番 → 枠番。"""
        self._load(race_id[:8])
        return self._frames[race_id[:8]].get(race_id, {})

    def _load(self, day: str) -> None:
        if day in self._posts:
            return
        files = [file for file in self._shelf.files(day, CARD) if file.path.suffix == ".gz"]
        posts, frames = self._from_records([record for file in files for record in file.records()]) if files else self._from_tables(day)
        self._posts[day], self._frames[day] = dict(sorted(posts.items(), key=lambda item: (item[1], item[0]))), frames

    @staticmethod
    def _from_records(records: list[bytes]) -> tuple[dict[str, int], dict[str, dict[int, int]]]:
        posts: dict[str, int] = {}
        frames: dict[str, dict[int, int]] = {}
        for record in records:
            if record[:2] == b"RA" and record[POST].isdigit():
                posts[record[RACE_KEY].decode("ascii")] = RaceCards.minute(record[POST].decode("ascii"))
            elif record[:2] == b"SE" and record[HORSE_NO].isdigit() and record[FRAME].isdigit():
                frames.setdefault(record[RACE_KEY].decode("ascii"), {})[int(record[HORSE_NO])] = int(record[FRAME])
        return posts, frames

    def _from_tables(self, day: str) -> tuple[dict[str, int], dict[str, dict[int, int]]]:
        for folder in (folder for folder in self._tables if (folder / "races.parquet").exists()):
            races = pd.read_parquet(folder / "races.parquet", columns=["race_id", "post_time"], filters=[("date", "==", f"{day[:4]}-{day[4:6]}-{day[6:]}")])
            races = races[races["post_time"].str.fullmatch(r"\d{4}")]
            if len(races):
                entries = pd.read_parquet(folder / "entries.parquet", columns=["race_id", "horse_no", "frame"], filters=[("race_id", "in", list(races["race_id"]))])
                return ({race_id: self.minute(text) for race_id, text in zip(races["race_id"], races["post_time"])},
                        {race_id: dict(zip(part["horse_no"].astype(int), part["frame"].astype(int))) for race_id, part in entries.groupby("race_id")})
        return {}, {}

    @staticmethod
    def minute(text: str) -> int:
        """「1525」→ 0 時からの分。"""
        return int(text[:2]) * 60 + int(text[2:])
