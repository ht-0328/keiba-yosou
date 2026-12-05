"""1レースの予想を、レースの型・型ごとの印・型ごとの買い目・公開ルールの単勝にまとめて読む。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from 今週の予想.public_win import PublicWin
from 今週の予想.race_type import RaceType
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks

_TOP_MARK = "◎"


@dataclass(frozen=True)
class TypedForecast:
    """発走前の通知（``RaceMessage``）とその日の結果（``RaceResult``）が、同じ判定を使うための入口。

    ``marks`` は 馬番 → 印（型を判定できないレースは空で、前からの印をそのまま使う）。``top_reason`` は ◎ にした理由。
    ``public_win`` は、型ごとの買い目とは別に通知に添える、公開ルール（全レース）の単勝。
    """

    race_type: RaceType
    marks: dict[int, str]
    top_reason: str
    bets: TypeBets
    public_win: PublicWin

    @classmethod
    def of(cls, forecast: dict[str, Any]) -> TypedForecast:
        race_type = RaceType.of(forecast)
        marker = TypeMarks()
        marks, bets = marker.of(forecast, race_type), TypeBets.of(forecast, race_type)
        top = next((number for number, mark in marks.items() if mark == _TOP_MARK), None)
        return cls(race_type, marks, marker.top_reason(forecast, race_type), bets, PublicWin.of(forecast, top, bets.tickets))

    @property
    def top(self) -> int | None:
        """◎ の馬番（型を判定できなければ None）。"""
        return next((number for number, mark in self.marks.items() if mark == _TOP_MARK), None)

    def stakes(self) -> list[tuple[str, str, int]]:
        """通知に出した買い目の全部（型ごとの買い目と、公開ルールの単勝。同じ単勝は1回だけ）の、精算に使う並び。"""
        return [*self.bets.stakes(), *self.public_win.extra_stakes()]
