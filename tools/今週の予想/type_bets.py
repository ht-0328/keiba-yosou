"""レースの型ごとの買い目: 型に合う買い方の1種類だけを決める。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from 今週の予想.bet_shapes import BetShapes
from 今週の予想.corrected_win import by_probability, corrected_win
from 今週の予想.forecast_columns import HORSE_NO, PUBLIC_RULE, WIN_ODDS
from 今週の予想.race_type import CONFIDENT, OPEN, UPSET, RaceType
from 今週の予想.ticket_rules import UPSET_EXACTA_LABEL, UPSET_EXACTA_VALUE_LINE

#: 1点の金額（円）。
STAKE_YEN = 100
#: 自信ありで買う線: ◎（勝つ確率1位の馬）の期待値（直した1着の確率 × 単勝オッズ）。
CONFIDENT_VALUE_LINE = 1.05
#: 混戦で買う線: ◎（期待値1位の馬。公開ルールの直した ◎）の期待値と、馬単の相手の頭数（◎ を除いた勝つ確率の高い順）。
OPEN_VALUE_LINE = 1.20
OPEN_PARTNERS = 4
#: 券種の名前（払戻を引くときの名前）。
WIN, EXACTA = "単勝", "馬単"


@dataclass(frozen=True)
class TypeBets:
    """1レースの、型ごとの買い目（1点 ``STAKE_YEN`` 円）。買わないレースは ``tickets`` が空で、``reason`` に理由。

    - 自信あり（的中狙い）: ◎ = 勝つ確率1位の馬。◎ の期待値が ``CONFIDENT_VALUE_LINE`` 以上のとき、馬単 ◎→○（勝つ確率2位の馬）の1点。
    - 混戦（期待値狙い）: ◎ = 期待値1位の馬（単勝 30倍以下。公開ルールの直した ◎）。◎ の期待値が ``OPEN_VALUE_LINE`` 以上のとき、
      単勝 ◎ と、馬単 ◎→相手（◎ を除いた勝つ確率の高い順に ``OPEN_PARTNERS`` 頭）。
    - 荒れる（高配当狙い）: 予想に入っている荒れる型の馬単（``UPSET_EXACTA_LABEL``。60倍以上で期待値 1.15 以上の組を確率の高い順に 10点まで）の全部。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    例: 混戦で ◎ が 5番・期待値 1.31・相手が 3・8・11・2 なら「単勝 5 100円 ／ 馬単 1着流し 5 → 2・3・8・11 各 100円（5点 500円。◎ の期待値 1.31）」。
    """

    tickets: tuple[tuple[str, str, int], ...]
    shown: str
    reason: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], race_type: RaceType) -> TypeBets:
        makers = {CONFIDENT: cls._confident, OPEN: cls._open, UPSET: cls._upset}
        if race_type.kind not in makers:
            return cls((), "", race_type.reason or "型を判定できない")
        return makers[race_type.kind](forecast)

    @property
    def yen(self) -> int:
        return sum(yen for _, _, yen in self.tickets)

    def line(self) -> str:
        """通知の1行（例 ``買い目（合計 100円）: 馬単 3→7 100円（◎ の期待値 1.08）``）。買わなければ「買い目: なし（理由）」。"""
        if not self.tickets:
            return f"買い目: なし（{self.reason}）"
        return f"買い目（合計 {self.yen:,}円）: {self.shown}"

    def stakes(self) -> list[tuple[str, str, int]]:
        """精算に使う、（券種の名前, 組番, 金額）の並び。買わなければ空。"""
        return list(self.tickets)

    @classmethod
    def _confident(cls, forecast: dict[str, Any]) -> TypeBets:
        order = by_probability(forecast)
        top, second = order[0], order[1]
        odds = _win_odds(forecast).get(top)
        if odds is None:
            return cls((), "", "◎ の単勝オッズが無い")
        value = corrected_win(forecast)[top] * odds
        if value < CONFIDENT_VALUE_LINE:
            return cls((), "", f"◎ の期待値 {value:.2f}。{CONFIDENT_VALUE_LINE:.2f} 以上で買う")
        return cls(((EXACTA, _code(top, second), STAKE_YEN),), f"{EXACTA} {top}→{second} {STAKE_YEN:,}円（◎ の期待値 {value:.2f}）")

    @classmethod
    def _open(cls, forecast: dict[str, Any]) -> TypeBets:
        judged = forecast.get(PUBLIC_RULE) or {}
        if not judged.get("ready"):
            return cls((), "", str(judged.get("reason") or "期待値1位の馬を決められない"))
        top, value = int(judged["top"]), float(judged["value"])
        if value < OPEN_VALUE_LINE:
            return cls((), "", f"◎ の期待値 {value:.2f}。{OPEN_VALUE_LINE:.2f} 以上で買う")
        partners = [number for number in by_probability(forecast) if number != top][:OPEN_PARTNERS]
        tickets = ((WIN, f"{top:02d}", STAKE_YEN), *((EXACTA, _code(top, partner), STAKE_YEN) for partner in partners))
        exacta = BetShapes().text([f"{top}→{partner}" for partner in partners])
        shown = (f"{WIN} {top} {STAKE_YEN:,}円 ／ {EXACTA} {exacta} 各 {STAKE_YEN:,}円"
                 f"（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円。◎ の期待値 {value:.2f}）")
        return cls(tickets, shown)

    @classmethod
    def _upset(cls, forecast: dict[str, Any]) -> TypeBets:
        picked = upset_tickets(forecast)
        if not picked:
            return cls((), "", f"60倍以上で期待値 {UPSET_EXACTA_VALUE_LINE:.2f} 以上の馬単が無い")
        tickets = tuple((EXACTA, str(ticket["combo"]), STAKE_YEN) for ticket in picked)
        shapes = BetShapes().text([str(ticket["label"]) for ticket in picked])
        each = "" if len(tickets) == 1 else "各 "
        return cls(tickets, f"{EXACTA} {shapes} {each}{STAKE_YEN:,}円（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円）")


def upset_tickets(forecast: dict[str, Any]) -> list[dict[str, Any]]:
    """予想に入っている荒れる型の馬単の点（外した点は除く）。"""
    return [ticket for ticket in forecast.get("tickets") or [] if ticket.get("rule") == UPSET_EXACTA_LABEL and not ticket.get("dropped")]


def _win_odds(forecast: dict[str, Any]) -> dict[int, float]:
    """馬番 → 単勝オッズ（無い馬は入らない）。"""
    return {int(horse[HORSE_NO]): float(horse[WIN_ODDS]) for horse in forecast.get("horses") or []
            if horse.get(HORSE_NO) is not None and isinstance(horse.get(WIN_ODDS), (int, float))}


def _code(first: int, second: int) -> str:
    """馬単の組番（1着・2着の順に2桁ずつ）。"""
    return f"{first:02d}{second:02d}"
