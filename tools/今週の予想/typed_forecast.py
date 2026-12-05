"""1レースの予想を、レースの型・型ごとの印・型ごとの買い目の3つにまとめて読む。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from 今週の予想.race_type import RaceType
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks


@dataclass(frozen=True)
class TypedForecast:
    """発走前の通知（``RaceMessage``）とその日の結果（``RaceResult``）が、同じ判定を使うための入口。

    ``marks`` は 馬番 → 印（型を判定できないレースは空で、前からの印をそのまま使う）。``top_reason`` は ◎ にした理由。
    """

    race_type: RaceType
    marks: dict[int, str]
    top_reason: str
    bets: TypeBets

    @classmethod
    def of(cls, forecast: dict[str, Any]) -> TypedForecast:
        race_type = RaceType.of(forecast)
        marker = TypeMarks()
        return cls(race_type, marker.of(forecast, race_type), marker.top_reason(forecast, race_type), TypeBets.of(forecast, race_type))

    @property
    def top(self) -> int | None:
        """◎ の馬番（型を判定できなければ None）。"""
        return next((number for number, mark in self.marks.items() if mark == "◎"), None)
