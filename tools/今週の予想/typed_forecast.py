"""1レースの予想を、レースの型・実際にやること（狙いか見送り）・印（型ごとの ◎○▲△ と、足す ☆・注・消）・型ごとの買い目にまとめて読む。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from 今週の予想.race_type import SKIP, RaceType
from 今週の予想.side_marks import SideMarks
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks

_TOP_MARK = "◎"
_OUT_MARK = "消"


@dataclass(frozen=True)
class TypedForecast:
    """発走前の通知（``RaceMessage``）とその日の結果（``RaceResult``）が、同じ判定を使うための入口。

    通知が言うこと（型の狙い・印）と、やること（買い目）を食い違わせないために、ここで1つにまとめる。買い目を先に決め、印は買うものに合わせて付ける
    （単勝を買う馬は ◎。組だけを買うレースは、買う組の馬に付ける。``TypeMarks``）。
    ``marks`` は 馬番 → 印（型ごとの ◎○▲△ のあとに、型の印の付かなかった馬に足す ☆・注・消（``SideMarks``）。☆・注 は買う組に入っている馬だけに出す
    （買い目に入らない印は出さない）。型を判定できないレースは空で、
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
        side = _with_bet_role(side, _horses(bets.tickets))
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
        """買い目に、印の無い馬が入っているレースの1行。無ければ空。
        印は5頭までで、高配当の買い目（馬単・ワイド・3連複）は組ごとの確率とオッズで選ぶので、買う馬が印より多くなることがある。隠さずに知らせる。

        例: 「※ 高配当の買い目は、組ごとの確率とオッズで選ぶので、印の無い 1・3 も入る」。
        """
        unmarked = sorted(_horses(self.bets.tickets) - set(self.marks))
        if not unmarked:
            return ""
        return f"※ 高配当の買い目は、組ごとの確率とオッズで選ぶので、印の無い {'・'.join(str(number) for number in unmarked)} も入る"

    def stakes(self) -> list[tuple[str, str, int]]:
        """通知に出した買い目の、精算に使う並び。"""
        return self.bets.stakes()


def _horses(tickets: tuple[tuple[str, str, int], ...]) -> set[int]:
    """買う点に入っている馬番の全部。"""
    return {int(combo[index:index + 2]) for _, combo, _ in tickets for index in range(0, len(combo), 2)}


def _with_bet_role(side: dict[int, tuple[str, str]], bought: set[int]) -> dict[int, tuple[str, str]]:
    """足す印（☆・注・消）のうち、通知に出すものだけを残す。買い目に入らない印は予想として意味が無いので、☆・注 は、買う組に入っている馬だけに出す
    （利用者の決定）。消 は「危険な人気馬」の印なので、いつも出す。☆・注・消 の馬が買う組に入っているときは、理由にそのことを添える。"""
    kept = {}
    for number, (mark, reason) in side.items():
        if mark == _OUT_MARK:
            kept[number] = (mark, f"{reason}。ただし、買う組に入っている" if number in bought else reason)
        elif number in bought:
            kept[number] = (mark, f"{reason}。買う組に入っている")
    return kept
