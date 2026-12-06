"""1レースの予想を、レースの型・実際にやること（狙いか見送り）・印（型ごとの ◎○▲△ と、足す ☆・注・消）・型ごとの買い目にまとめて読む。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from yosou.shared.betting import TicketType

from 今週の予想.race_type import SKIP, RaceType
from 今週の予想.side_marks import SideMarks
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks

_TOP_MARK = "◎"
#: 印からでなく、組ごとの確率とオッズで選ぶ買い目の券種（高配当の買い目から足すもの）。
_COMBO_PICKED: tuple[str, ...] = (TicketType.WIDE.label, TicketType.TRIO.label)


@dataclass(frozen=True)
class TypedForecast:
    """発走前の通知（``RaceMessage``）とその日の結果（``RaceResult``）が、同じ判定を使うための入口。

    通知が言うこと（型の狙い・印）と、やること（買い目）を食い違わせないために、ここで1つにまとめる。買い目を先に決め、印は買うものに合わせて付ける
    （単勝を買う馬は ◎。組だけを買うレースは、買う組の馬に付ける。``TypeMarks``）。
    ``marks`` は 馬番 → 印（型ごとの ◎○▲△ のあとに、型の印の付かなかった馬に足す ☆・注・消（``SideMarks``）。型を判定できないレースは空で、
    前からの印をそのまま使う）。``top_reason`` は ◎ にした理由、``reasons`` は 馬番 → その印を付けた理由（◎・☆・注・消 の馬だけ）。
    ``caution`` は、危険な人気馬に型の印が付いているときの1行（無ければ空）。
    """

    race_type: RaceType
    marks: dict[int, str]
    top_reason: str
    bets: TypeBets
    reasons: dict[int, str] = field(default_factory=dict)
    caution: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any]) -> TypedForecast:
        race_type = RaceType.of(forecast)
        marker, side_marks = TypeMarks(), SideMarks()
        bets = TypeBets.of(forecast, race_type)
        marks = marker.of(forecast, race_type, bets.tickets)
        top = next((number for number, mark in marks.items() if mark == _TOP_MARK), None)
        top_reason = marker.top_reason(forecast, race_type, bets.tickets)
        side = side_marks.of(forecast, marks) if marks else {}
        caution = side_marks.caution(forecast, marks) if marks else ""
        reasons = {**({top: top_reason} if top is not None else {}), **{number: reason for number, (_, reason) in side.items()}}
        marks = {**marks, **{number: mark for number, (mark, _) in side.items()}}
        return cls(race_type, marks, top_reason, bets, reasons, caution)

    @property
    def top(self) -> int | None:
        """◎ の馬番（型を判定できなければ None）。"""
        return next((number for number, mark in self.marks.items() if mark == _TOP_MARK), None)

    @property
    def aim(self) -> str:
        """このレースで実際にやること: 買い目の出るレースは型の狙い（例 ``的中狙い``）、出ないレースは ``見送り``。型を判定できなければ空。"""
        if not self.race_type.judged:
            return ""
        return self.race_type.aim if self.bets.tickets else SKIP

    def type_line(self) -> str:
        """通知の型の1行。買い目の出ないレースは、狙いの代わりに見送りと出す。"""
        return self.race_type.text(bool(self.bets.tickets))

    def bet_note(self) -> str:
        """組ごとに選ぶ買い目（高配当のワイド・3連複）に、印の無い馬が入っているレースの1行。無ければ空。
        印は5頭までで、高配当のワイド・3連複は組ごとの確率とオッズで選ぶので、買う馬が印より多くなることがある。隠さずに知らせる。

        例: 「※ 高配当のワイド・3連複は、組ごとの確率とオッズで選ぶ買い目なので、印の無い 1・3 も入る」。
        """
        horses = {int(combo[index:index + 2]) for ticket_type, combo, _ in self.bets.tickets if ticket_type in _COMBO_PICKED
                  for index in range(0, len(combo), 2)}
        unmarked = sorted(horses - set(self.marks))
        if not unmarked:
            return ""
        return f"※ 高配当のワイド・3連複は、組ごとの確率とオッズで選ぶ買い目なので、印の無い {'・'.join(str(number) for number in unmarked)} も入る"

    def stakes(self) -> list[tuple[str, str, int]]:
        """通知に出した買い目の、精算に使う並び。"""
        return self.bets.stakes()
