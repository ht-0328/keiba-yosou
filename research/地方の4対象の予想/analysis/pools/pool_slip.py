"""1つのレース・1つのレコード種別（O1〜O6・OA）・1つの発表時刻の、オッズのレコード。

発表時刻は種別ごとに持つ。提供元の更新の途中で取ると、1回の取得の中でも O1・O2 と O3〜O6・OA の発表時刻が 1 分ずれることがあるため。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class OddsSlip:
    record: bytes
    at: int                 # 発表時刻（開催日の 0 時からの分。前の日の発売の分は負）
    taken: datetime         # この発表分を、最初に手元に取った時刻
    path: Path              # そのファイル

    @property
    def spec(self) -> str:
        return self.record[:2].decode("ascii")

    @property
    def kind(self) -> str:
        """データ区分（1 発売中・3 締切・4 と 5 確定・9 中止）。"""
        return chr(self.record[2])

    def taken_minute(self) -> float:
        """手元に取った時刻（開催日の 0 時からの分）。"""
        return (self.taken - datetime.strptime(self.record[11:19].decode("ascii"), "%Y%m%d")).total_seconds() / 60.0
