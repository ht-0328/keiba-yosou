"""これから判断する1レース。対象ごとの本番の部品（live_<対象>.py の decide）に渡す。"""

from __future__ import annotations

from dataclasses import dataclass

from arrival import Arrival


@dataclass(frozen=True)
class LiveRace:
    race_id: str
    day: str                        # 開催日（YYYY-MM-DD）
    target: str                     # 4対象のどれか
    post: int                       # 発走（開催日の 0 時からの分）
    arrival: Arrival | None         # 手元に届いている単勝・複勝・枠連の発表（無ければ None）
    replay: bool = False            # 過去のレースで確かめているか（結果の入った行を、出馬表の行として扱う。結果の列は使わない）

    @property
    def stamp(self) -> str:
        """開催日の8桁（race_id の頭）。"""
        return self.race_id[:8]
