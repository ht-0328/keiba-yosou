"""レースの型ごとの買い目: 型に合う買い方を決める（型の主な買い目と、混戦・荒れるに足す高配当のワイド・3連複）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from yosou.shared.betting import TicketType

from 今週の予想.bet_shapes import BetShapes
from 今週の予想.corrected_win import by_probability, corrected_win
from 今週の予想.forecast_columns import HORSE_NO, PUBLIC_RULE, WIN_ODDS
from 今週の予想.race_type import CONFIDENT, OPEN, UPSET, RaceType
from 今週の予想.ticket_rules import HIGH_PAYOUT_LABELS, UPSET_EXACTA_LABEL, UPSET_EXACTA_VALUE_LINE

#: 1点の金額（円）。
STAKE_YEN = 100
#: 自信ありで買う線: ◎（勝つ確率1位の馬）の期待値（直した1着の確率 × 単勝オッズ）。
CONFIDENT_VALUE_LINE = 1.05
#: 混戦で買う線: ◎（期待値1位の馬。公開ルールの直した ◎）の期待値と、馬単の相手の頭数（◎ を除いた勝つ確率の高い順）。
OPEN_VALUE_LINE = 1.20
OPEN_PARTNERS = 4
#: 混戦で高配当のワイドを足す線: ◎（期待値1位の馬）の期待値。高配当の3連複は、混戦なら線なしで足す。
OPEN_WIDE_VALUE_LINE = 1.10
#: 荒れるで ◎（期待値1位の馬）から買う線。混戦と同じ買い方（単勝 ◎ と、馬単 ◎→相手）を、荒れるのレースでも線以上なら買う。
UPSET_VALUE_LINE = 1.20
#: 荒れるで高配当のワイドを足す線: 期待値1位の馬（公開ルールの直した ◎）の期待値。
UPSET_WIDE_VALUE_LINE = 1.20
#: 荒れるで高配当の3連複を足す線: 1番人気の単勝オッズ（倍）。
UPSET_TRIO_FAVORITE_LINE = 3.5
#: 券種の名前（払戻を引くときの名前）。
WIN, EXACTA = "単勝", "馬単"
#: 買い方ごとの書き方をつなぐ字。
_PART_JOIN = " ／ "
#: 買い方1つぶん: 精算に使う点（券種の名前, 組番, 金額）の並びと、通知の書き方。
_Part = tuple[tuple[tuple[str, str, int], ...], str]


@dataclass(frozen=True)
class TypeBets:
    """1レースの、型ごとの買い目（1点 ``STAKE_YEN`` 円）。買わないレースは ``tickets`` が空で、``reason`` に理由。
    ``parts`` は買い方ごとの書き方（型の主な買い目・高配当のワイド・高配当の3連複の順。買うものだけ）。

    - 自信あり（的中狙い）: ◎ = 勝つ確率1位の馬。◎ の期待値が ``CONFIDENT_VALUE_LINE`` 以上のとき、馬単 ◎→○（勝つ確率2位の馬）の1点。
    - 混戦（期待値狙い）: ◎ = 期待値1位の馬（単勝 30倍以下。公開ルールの直した ◎）。◎ の期待値が ``OPEN_VALUE_LINE`` 以上のとき、
      単勝 ◎ と、馬単 ◎→相手（◎ を除いた勝つ確率の高い順に ``OPEN_PARTNERS`` 頭）。
      足す買い目: ◎ の期待値が ``OPEN_WIDE_VALUE_LINE`` 以上なら高配当のワイド、線なしで高配当の3連複。
    - 荒れる（高配当狙い）: 予想に入っている荒れる型の馬単（``UPSET_EXACTA_LABEL``。60倍以上で期待値 1.15 以上の組を確率の高い順に 10点まで）の全部。
      期待値1位の馬の期待値が ``UPSET_VALUE_LINE`` 以上なら、混戦と同じ 単勝 ◎ と 馬単 ◎→相手 も買う（同じ馬単の組は1回だけ）。
      足す買い目: 期待値1位の馬の期待値が ``UPSET_WIDE_VALUE_LINE`` 以上なら高配当のワイド、1番人気の単勝が ``UPSET_TRIO_FAVORITE_LINE`` 倍以上なら高配当の3連複。
    高配当のワイド・3連複は、予想に入っている高配当の買い目（``HIGH_PAYOUT_LABELS``。券種ごとの高配当の線以上・期待値の線以上の組を 10点まで）の全部。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    例: 混戦で ◎ が 5番・期待値 1.31・相手が 3・8・11・2、高配当のワイドが 5-13 の1点なら
    「単勝 5 100円 ／ 馬単 1着流し 5 → 2・3・8・11 各 100円（5点 500円。◎ の期待値 1.31） ／ ワイド（高配当） 5-13 100円（1点 100円）」。
    """

    tickets: tuple[tuple[str, str, int], ...]
    parts: tuple[str, ...] = ()
    reason: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], race_type: RaceType) -> TypeBets:
        makers = {CONFIDENT: cls._confident, OPEN: cls._open, UPSET: cls._upset}
        if race_type.kind not in makers:
            return cls((), (), race_type.reason or "型を判定できない")
        return makers[race_type.kind](forecast)

    @property
    def yen(self) -> int:
        return sum(yen for _, _, yen in self.tickets)

    @property
    def shown(self) -> str:
        """買い方ごとの書き方を1行につないだもの。買わなければ空。"""
        return _PART_JOIN.join(self.parts)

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
            return cls((), (), "◎ の単勝オッズが無い")
        value = corrected_win(forecast)[top] * odds
        if value < CONFIDENT_VALUE_LINE:
            return cls((), (), f"◎ の期待値 {value:.2f}。{CONFIDENT_VALUE_LINE:.2f} 以上で買う")
        return cls(((EXACTA, _code(top, second), STAKE_YEN),), (f"{EXACTA} {top}→{second} {STAKE_YEN:,}円（◎ の期待値 {value:.2f}）",))

    @classmethod
    def _open(cls, forecast: dict[str, Any]) -> TypeBets:
        judged = forecast.get(PUBLIC_RULE) or {}
        if not judged.get("ready"):
            return cls((), (), str(judged.get("reason") or "期待値1位の馬を決められない"))
        top, value = int(judged["top"]), float(judged["value"])
        wide = value >= OPEN_WIDE_VALUE_LINE
        parts = [_open_part(forecast, top, value) if value >= OPEN_VALUE_LINE else None,
                 _high_part(forecast, TicketType.WIDE) if wide else None, _high_part(forecast, TicketType.TRIO)]
        missing = "高配当のワイド・3連複も無い" if wide else "高配当の3連複も無い"
        return cls._joined(parts, f"◎ の期待値 {value:.2f}。{OPEN_VALUE_LINE:.2f} 以上で買う。{missing}")

    @classmethod
    def _upset(cls, forecast: dict[str, Any]) -> TypeBets:
        judged = forecast.get(PUBLIC_RULE) or {}
        value = float(judged["value"]) if judged.get("ready") else None
        main = _open_part(forecast, int(judged["top"]), value) if value is not None and value >= UPSET_VALUE_LINE else None
        wide = value is not None and value >= UPSET_WIDE_VALUE_LINE
        odds = _win_odds(forecast)
        trio = bool(odds) and min(odds.values()) >= UPSET_TRIO_FAVORITE_LINE
        parts = [main, _upset_part(forecast, main), _high_part(forecast, TicketType.WIDE) if wide else None,
                 _high_part(forecast, TicketType.TRIO) if trio else None]
        added = "・".join(name for name, on in ((TicketType.WIDE.label, wide), (TicketType.TRIO.label, trio)) if on)
        missing = f"。高配当の{added}も無い" if added else ""
        if value is None:
            return cls._joined(parts, f"60倍以上で期待値 {UPSET_EXACTA_VALUE_LINE:.2f} 以上の馬単が無い{missing}")
        return cls._joined(parts, f"◎ の期待値 {value:.2f}。{UPSET_VALUE_LINE:.2f} 以上で単勝と馬単を買う。"
                                  f"60倍以上で期待値 {UPSET_EXACTA_VALUE_LINE:.2f} 以上の馬単も無い{missing}")

    @classmethod
    def _joined(cls, parts: list[_Part | None], reason: str) -> TypeBets:
        """買い方ごとの点と書き方を1つにまとめる。買うものが1つも無ければ、買わない理由だけ。"""
        bought = [part for part in parts if part is not None]
        if not bought:
            return cls((), (), reason)
        return cls(tuple(ticket for tickets, _ in bought for ticket in tickets), tuple(text for _, text in bought))


def upset_tickets(forecast: dict[str, Any]) -> list[dict[str, Any]]:
    """予想に入っている荒れる型の馬単の点（外した点は除く）。"""
    return _tickets_of(forecast, UPSET_EXACTA_LABEL)


def _tickets_of(forecast: dict[str, Any], rule: str) -> list[dict[str, Any]]:
    """予想に入っている、その買い方の名前の点（外した点は除く）。"""
    return [ticket for ticket in forecast.get("tickets") or [] if ticket.get("rule") == rule and not ticket.get("dropped")]


def _open_part(forecast: dict[str, Any], top: int, value: float) -> _Part:
    """混戦の主な買い目: 単勝 ◎ と、馬単 ◎→相手。"""
    partners = [number for number in by_probability(forecast) if number != top][:OPEN_PARTNERS]
    tickets = ((WIN, f"{top:02d}", STAKE_YEN), *((EXACTA, _code(top, partner), STAKE_YEN) for partner in partners))
    exacta = BetShapes().text([f"{top}→{partner}" for partner in partners])
    return tickets, (f"{WIN} {top} {STAKE_YEN:,}円 ／ {EXACTA} {exacta} 各 {STAKE_YEN:,}円"
                     f"（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円。◎ の期待値 {value:.2f}）")


def _upset_part(forecast: dict[str, Any], main: _Part | None = None) -> _Part | None:
    """荒れるの買い目: 荒れる型の馬単の全部（``main`` の馬単と同じ組は、同じ馬券を2回買わないように除く）。無ければ None。"""
    held = {combo for ticket_type, combo, _ in (main[0] if main else ()) if ticket_type == EXACTA}
    return _listed_part([ticket for ticket in upset_tickets(forecast) if str(ticket["combo"]) not in held], EXACTA)


def _high_part(forecast: dict[str, Any], ticket_type: TicketType) -> _Part | None:
    """高配当の買い目のうち、その券種の全部（書き方の名前は ``ワイド（高配当）`` など）。無ければ None。"""
    return _listed_part(_tickets_of(forecast, HIGH_PAYOUT_LABELS[ticket_type]), HIGH_PAYOUT_LABELS[ticket_type])


def _listed_part(picked: list[dict[str, Any]], name: str) -> _Part | None:
    """予想に入っている点をそのまま買う買い方（1点 ``STAKE_YEN`` 円）。点が無ければ None。"""
    if not picked:
        return None
    tickets = tuple((str(ticket["ticket_type"]), str(ticket["combo"]), STAKE_YEN) for ticket in picked)
    shapes = BetShapes().text([str(ticket["label"]) for ticket in picked])
    each = "" if len(tickets) == 1 else "各 "
    return tickets, f"{name} {shapes} {each}{STAKE_YEN:,}円（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円）"


def _win_odds(forecast: dict[str, Any]) -> dict[int, float]:
    """馬番 → 単勝オッズ（無い馬は入らない）。"""
    return {int(horse[HORSE_NO]): float(horse[WIN_ODDS]) for horse in forecast.get("horses") or []
            if horse.get(HORSE_NO) is not None and isinstance(horse.get(WIN_ODDS), (int, float))}


def _code(first: int, second: int) -> str:
    """馬単の組番（1着・2着の順に2桁ずつ）。"""
    return f"{first:02d}{second:02d}"
