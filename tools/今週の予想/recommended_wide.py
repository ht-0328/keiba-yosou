"""推奨買目: 高配当の買い目のワイドのうち、◎ と印の付いた馬（○▲△☆注）の組だけを買う。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from yosou.shared.betting import TicketType

from 今週の予想.bet_shapes import BetShapes
from 今週の予想.forecast_columns import HIGH_PAYOUT, HORSE_NO, MARK
from 今週の予想.ticket_rules import HIGH_PAYOUT_LABELS, POINT_YEN

#: 見出しのことば。
LABEL = "推奨買目"
#: 買い方の名前（見出しに添える）。
SHAPE = "ワイド ◎−印"
#: ◎ の相手にしてよい印。無印と消は相手にしない。
PARTNER_MARKS: frozenset[str] = frozenset({"○", "▲", "△", "☆", "注"})
#: 券種の名前（払戻を引くときの名前）。
WIDE = TicketType.WIDE.label
#: 元にする高配当の買い目の買い方の名前（``ワイド（高配当）``）。
_HIGH_PAYOUT_WIDE = HIGH_PAYOUT_LABELS[TicketType.WIDE]
#: 出す時点（予想の JSON の timing）。
_RACE_DAY = "当日"
_TOP_MARK = "◎"


@dataclass(frozen=True)
class RecommendedWide:
    """1レースの推奨買目。予想の JSON の高配当の買い目（``ワイド（高配当）``。予想「高配当の組が当たるかを予想」の確率 × オッズが 1.05 以上で、
    ワイドのオッズが 10倍以上の組）のうち、◎ と ``PARTNER_MARKS`` の印の馬の組だけを、1点 ``POINT_YEN`` 円で買う。

    高配当の買い目は、相手を印に関係なく選ぶ（無印や消の馬も入る）。確定オッズで年ごとに確かめた 2020〜2026年では、◎ 入りのワイドのうち
    相手に印がある組は 7年とも回収率 100% を超え（合計 約133%）、相手が無印の組は年で 41〜186% と崩れた（設計書「買うレースと買い目を決める」08 の 2）。
    1レースの文（``RaceDescriber``）・発走前の通知（``RaceMessage``）・その日の結果（``RaceResult``）が同じ判定を使う。

    例: ◎ 3、○ 9、注 12、無印 5 で、高配当のワイドが 3-9・3-12・3-5・9-12 なら、推奨買目は 3-9 と 3-12 の2点
    （``推奨買目（ワイド ◎−印）: ワイド 流し 軸 3 − 相手 9・12 各 100円（2点 200円）``）。
    """

    tickets: tuple[dict[str, Any], ...]
    reason: str

    @classmethod
    def of(cls, forecast: dict[str, Any]) -> RecommendedWide:
        if forecast.get("timing") != _RACE_DAY:
            return cls((), "当日の予想で出す")
        conditions = forecast.get(HIGH_PAYOUT)
        if not conditions:
            return cls((), "この予想には入っていない（前の版の予想）")
        if not conditions.get("ready"):
            return cls((), "高配当の予想の学習済みモデルが無い")
        marks = _marks(forecast)
        top = next((number for number, mark in marks.items() if mark == _TOP_MARK), None)
        if top is None:
            return cls((), "◎ がいない")
        picked = tuple(ticket for ticket in forecast.get("tickets") or [] if _is_recommended(ticket, top, marks))
        return cls(picked, "" if picked else "高配当のワイドに ◎ と印の馬の組が無い")

    @property
    def points(self) -> int:
        return len(self.tickets)

    @property
    def yen(self) -> int:
        return POINT_YEN * self.points

    def line(self) -> str:
        """通知・1レースの文の1行。買う点が無ければ「なし（理由）」。"""
        if not self.tickets:
            return f"{LABEL}（{SHAPE}）: なし（{self.reason}）"
        shapes = BetShapes().text([str(ticket["label"]) for ticket in self.tickets])
        if self.points == 1:
            return f"{LABEL}（{SHAPE}）: {WIDE} {shapes} {POINT_YEN:,}円"
        return f"{LABEL}（{SHAPE}）: {WIDE} {shapes} 各 {POINT_YEN:,}円（{self.points}点 {self.yen:,}円）"

    def stakes(self) -> list[tuple[str, str, int]]:
        """精算に使う、（券種の名前, 組番, 金額）の並び。買わなければ空。"""
        return [(WIDE, str(ticket["combo"]), POINT_YEN) for ticket in self.tickets]


def _marks(forecast: dict[str, Any]) -> dict[int, str]:
    """馬番 → 印。"""
    return {int(horse[HORSE_NO]): str(horse.get(MARK) or "") for horse in forecast.get("horses") or [] if horse.get(HORSE_NO) is not None}


def _is_recommended(ticket: dict[str, Any], top: int, marks: dict[int, str]) -> bool:
    """高配当のワイドの、外していない点で、◎ と印の馬の組か。"""
    if ticket.get("rule") != _HIGH_PAYOUT_WIDE or ticket.get("dropped"):
        return False
    horses = _horses(ticket)
    partners = [number for number in horses if number != top]
    return top in horses and len(partners) == 1 and marks.get(partners[0], "") in PARTNER_MARKS


def _horses(ticket: dict[str, Any]) -> list[int]:
    """組の馬番。``horses`` が無い点は、組番（2桁ずつ）から読む。"""
    if ticket.get("horses"):
        return [int(number) for number in ticket["horses"]]
    combo = str(ticket.get("combo") or "")
    return [int(combo[start:start + 2]) for start in range(0, len(combo), 2)]