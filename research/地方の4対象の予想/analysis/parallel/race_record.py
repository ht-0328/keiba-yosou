"""並行記録の、1レース分の判断（印・買い目・理由）。方式ごと・買う時刻ごとに1つ。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import decision

FAILED = "作れない"


@dataclass(frozen=True)
class RaceRecord:
    race_id: str
    date: str
    kind: str                                              # 通常・代替・見送り・作れない
    confidence: str
    marks: dict[int, str]
    bets: list[tuple[str, int, int, int, int]]             # （券種, a, b, c, 円）。枠連・枠単は枠番
    reasons: list[str]

    @classmethod
    def of(cls, made: decision.Decision, date: str) -> "RaceRecord":
        return cls(made.race_id, date, made.kind, made.confidence, {int(number): mark for number, mark in made.marks.items()}, [(bet[0], *map(int, bet[1:])) for bet in made.bets], list(made.reasons))

    @classmethod
    def failed(cls, race_id: str, date: str, reason: str) -> "RaceRecord":
        return cls(race_id, date, FAILED, "", {}, [], [reason])

    @classmethod
    def read(cls, saved: dict) -> "RaceRecord":
        return cls(**(saved | {"marks": {int(number): mark for number, mark in saved["marks"].items()}, "bets": [tuple(bet) for bet in saved["bets"]]}))

    def saved(self) -> dict:
        return asdict(self)

    def mark_text(self) -> str:
        """「◎3 ○1 ▲7」の形（印の順、同じ印は馬番の順）。"""
        order = sorted(self.marks.items(), key=lambda item: (decision.MARKS.index(item[1]), item[0]))
        return " ".join(f"{mark}{number}" for number, mark in order)
