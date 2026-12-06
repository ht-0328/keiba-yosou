"""1レースの、レースの型・型ごとの印・型ごとの買い目を1つにまとめる（発走前の通知とその日の結果が同じ判定を使うため）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from 今週の予想.big_upset_pick import BIG_UPSET_AIM
from 今週の予想.huge_upset_pick import HUGE_UPSET_AIM
from 今週の予想.race_type import SKIP, RaceType
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks

#: ◎ の印。
_TOP_MARK = "◎"


@dataclass(frozen=True)
class TypedForecast:
    """発走前の通知（``RaceMessage``）とその日の結果（``RaceResult``）が、同じ判定を使うための入口。

    通知が言うこと（型の狙い・印）と、やること（買い目）を食い違わせないために、ここで1つにまとめる。印は予想（見立て。オッズを見ない予想）で付け、
    ◎ だけは買う馬にする（``TypeMarks``）。買い目は、その印からだけ組む（``TypeBets``）。
    ``marks`` は 馬番 → 印（◎○▲△△☆消。型を判定できないレースは空で、前からの印をそのまま使う）。``top_reason`` は ◎ にした理由、
    ``reasons`` は 馬番 → その印を付けた理由（◎・☆・消 の馬だけ）。``caution`` は、消 の決まりに当たる馬に ◎ か ○ を付けたときの1行（無ければ空）。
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
        marks = TypeMarks().of(forecast, race_type)
        bets = TypeBets.of(forecast, race_type, marks)
        return cls(race_type, marks.as_dict(), marks.top_reason, bets, marks.reasons, marks.caution)

    @property
    def top(self) -> int | None:
        """◎ の馬番（型を判定できなければ None）。"""
        return next((number for number, mark in self.marks.items() if mark == _TOP_MARK), None)

    @property
    def aim(self) -> str:
        """このレースで実際にやること: 買い目の出るレースは型の狙い（例 ``的中狙い``）、出ないレースは ``見送り``。型を判定できなければ空。
        大荒れの買い目（``TypeBets`` の ``upset_tickets``）を買うレースは ``大荒れ狙い``（型の買い目もあれば ``期待値狙い・大荒れ狙い``）、
        超荒れの買い目（``huge_tickets``）を買うレースは ``超荒れ狙い``。"""
        if not self.race_type.judged:
            return ""
        if not self.bets.tickets:
            return SKIP
        aims = [self.race_type.aim] if self.bets.type_bought else []
        return "・".join([*aims, *([BIG_UPSET_AIM] if self.bets.upset_tickets else []), *([HUGE_UPSET_AIM] if self.bets.huge_tickets else [])])

    def type_line(self) -> str:
        """通知の型の1行。買い目の出ないレースは、狙いの代わりに見送りと出す。大荒れ・超荒れの買い目を買うレースは、そのことも狙いに出す。"""
        return self.race_type.text(bool(self.bets.tickets), self.aim if self.bets.tickets else "")

    def bet_note(self) -> str:
        """買い目に、印の無い馬が入っているレースの1行。買い目は印からだけ組むので、ふつうは空（入っていたら隠さずに知らせる）。
        超荒れの買い目は、穴の馬と全頭を使う決まりなので数えない（``TypeBets.mark_tickets``）。"""
        unmarked = sorted(_horses(self.bets.mark_tickets) - set(self.marks))
        if not unmarked:
            return ""
        return f"※ 買い目に、印の無い {'・'.join(str(number) for number in unmarked)} が入っている"

    def stakes(self) -> list[tuple[str, str, int]]:
        """通知に出した買い目の、精算に使う並び。"""
        return self.bets.stakes()


def _horses(tickets: tuple[tuple[str, str, int], ...]) -> set[int]:
    """買う点に入っている馬番の全部。"""
    return {int(combo[index:index + 2]) for _, combo, _ in tickets for index in range(0, len(combo), 2)}
