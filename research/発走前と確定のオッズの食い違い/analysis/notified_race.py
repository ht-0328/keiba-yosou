"""発走前の通知が予想した1レース。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class NotifiedRace:
    """``rid`` はレース、``made_at`` は通知が予想を作り終えた時刻、``post`` は発走時刻。

    ``seen`` は、通知が見た単勝オッズの断面の ``発表月日時分``（記録の単勝オッズと同じ断面を元DB から探したもの。``TargetFinder``）。
    探していない・見つからないときは None。
    """

    rid: str
    made_at: datetime
    post: datetime
    seen: str | None = None

    @property
    def day(self) -> date:
        """開催日。"""
        return self.post.date()

    @property
    def cutoff(self) -> str:
        """予想を作った時刻を、オッズの表の ``発表月日時分`` と同じ形（``MMDDhhmm``）にしたもの。これより後に発表された断面は、通知のときには無かった。"""
        return self.made_at.strftime("%m%d%H%M")
