"""1レースの判断（型・全頭の印・買い目の点と金額・買わない理由）を、保存して読み直せる形にしたもの。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from 今週の予想.forecast_columns import HORSE_NO
from 今週の予想.mark_rule import NO_MARK, TOP_MARK
from 今週の予想.typed_forecast import TypedForecast

#: 買い目の区分: 印から組んだ ◎ と ☆ の買い目・大荒れの買い目・超荒れの買い目・重賞の買い目。
MARK_GROUP, UPSET_GROUP, HUGE_GROUP, STAKES_GROUP = "印", "大荒れ", "超荒れ", "重賞"
#: 印の出どころ: 今までの予想の買い目が出ない重賞で、重賞特化予想の順位から付けた印。今までの印は空。
STAKES_SOURCE = "重賞特化予想"
#: 買う点1つ（券種の名前, 組番, 金額, 区分）。
DecidedTicket = tuple[str, str, int, str]


@dataclass(frozen=True)
class TypedDecision:
    """``TypedForecast``（その時の決まりで判定した結果）から、精算と見直しに要るものだけを取り出して持つ。

    通知のときに保存しておけば（``発走前の通知.NoticeRecord``）、あとで線や買い目の決まりを変えても、その日の結果は通知した内容のまま精算できる。
    ``kind`` は型（判定できなければ None）、``aim`` は実際にやること（型か見送り）、``marks`` は 馬番 → 印（全頭。印の無い馬は ``－``）、
    ``tickets`` は買う点（券種の名前, 組番, 金額, 区分）、``reason`` は買い目が無い理由、``skipped`` は見送った買い目と理由、
    ``stakes_state`` は重賞の買い目の区分（重賞でなければ空）、``type_reason`` は型を判定できなかった理由、
    ``parts`` は通知に書いた買い方ごとの文、``mark_reasons`` は 馬番 → 印の理由、
    ``mark_source`` は印の出どころ（重賞特化予想の印なら ``STAKES_SOURCE``。今までの印なら空）。

    例: 期待値狙いで 単勝 5 に 1,000円と 3連複（重賞）1-2-3 に 200円なら、``tickets`` は
    ``(("単勝", "05", 1000, "印"), ("3連複", "010203", 200, "重賞"))``。
    """

    kind: str | None
    aim: str = ""
    marks: dict[int, str] = field(default_factory=dict)
    tickets: tuple[DecidedTicket, ...] = ()
    reason: str = ""
    skipped: str = ""
    stakes_state: str = ""
    type_reason: str = ""
    parts: tuple[str, ...] = ()
    mark_reasons: dict[int, str] = field(default_factory=dict)
    mark_source: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], typed: TypedForecast) -> TypedDecision:
        """``typed`` は ``forecast`` を判定した結果。印の無い馬にも ``－`` を入れて全頭の印にする。型を判定できず印も無いレースは、印は空。"""
        bets = typed.bets
        unmarked = {number: NO_MARK for number in _numbers(forecast) if number not in typed.marks} if typed.marks else {}
        return cls(typed.race_type.kind, typed.aim, {**typed.marks, **unmarked}, tuple(_grouped(bets)), bets.reason, bets.skipped, bets.stakes_state,
                   "" if typed.race_type.judged else typed.race_type.reason, tuple(bets.parts), dict(typed.reasons),
                   STAKES_SOURCE if typed.stakes_led else "")

    @property
    def top(self) -> int | None:
        """◎ の馬番（印が無ければ None）。"""
        return next((number for number, mark in self.marks.items() if mark == TOP_MARK), None)

    @property
    def marked(self) -> dict[int, str]:
        """馬番 → 印（印の付いた馬だけ。付けた順）。"""
        return {number: mark for number, mark in self.marks.items() if mark != NO_MARK}

    def stakes(self, group: str | None = None) -> list[tuple[str, str, int]]:
        """精算に使う（券種の名前, 組番, 金額）の並び。``group`` を渡すと、その区分の点だけ。"""
        return [(ticket_type, combo, yen) for ticket_type, combo, yen, kind in self.tickets if group is None or kind == group]

    def to_dict(self) -> dict[str, Any]:
        return {"型": self.kind, "やること": self.aim, "型を判定できない理由": self.type_reason,
                "印": {str(number): mark for number, mark in self.marks.items()},
                "印の理由": {str(number): reason for number, reason in self.mark_reasons.items()},
                "買い目": [{"券種": ticket_type, "組番": combo, "金額": yen, "区分": kind} for ticket_type, combo, yen, kind in self.tickets],
                "買い目の書き方": list(self.parts), "買い目なしの理由": self.reason, "見送った買い目": self.skipped,
                "重賞の買い目の区分": self.stakes_state, "印の出どころ": self.mark_source}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> TypedDecision:
        tickets = tuple((str(ticket["券種"]), str(ticket["組番"]), int(ticket["金額"]), str(ticket["区分"])) for ticket in body.get("買い目") or ())
        return cls(body.get("型"), str(body.get("やること") or ""), {int(number): str(mark) for number, mark in (body.get("印") or {}).items()},
                   tickets, str(body.get("買い目なしの理由") or ""), str(body.get("見送った買い目") or ""),
                   str(body.get("重賞の買い目の区分") or ""), str(body.get("型を判定できない理由") or ""),
                   tuple(str(part) for part in body.get("買い目の書き方") or ()),
                   {int(number): str(reason) for number, reason in (body.get("印の理由") or {}).items()},
                   str(body.get("印の出どころ") or ""))


def _numbers(forecast: dict[str, Any]) -> list[int]:
    """予想の全頭の馬番（枠順がまだ無い馬は入らない）。"""
    return [int(horse[HORSE_NO]) for horse in forecast.get("horses") or [] if horse.get(HORSE_NO) is not None]


def _grouped(bets) -> list[DecidedTicket]:
    """買う点に区分を付ける。点の並びは ◎ と ☆ の買い目・大荒れ・超荒れ・重賞 の順（``TypeBets.tickets``）。"""
    counts = ((MARK_GROUP, len(bets.tickets) - len(bets.upset_tickets) - len(bets.huge_tickets) - len(bets.stakes_tickets)),
              (UPSET_GROUP, len(bets.upset_tickets)), (HUGE_GROUP, len(bets.huge_tickets)), (STAKES_GROUP, len(bets.stakes_tickets)))
    groups = [group for group, count in counts for _ in range(count)]
    return [(ticket_type, combo, yen, group) for (ticket_type, combo, yen), group in zip(bets.tickets, groups, strict=True)]
