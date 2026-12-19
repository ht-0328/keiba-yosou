"""重賞特化予想の印: 重賞特化予想の順位（``StakesForecast``）の上から ◎○▲△△・注、順位と別に大穴の ☆、先に決めた 消。"""

from __future__ import annotations

from typing import Any

from 今週の予想.corrected_win import corrected_values
from 今週の予想.danger_first import DangerFirst
from 今週の予想.forecast_columns import HORSE_NO
from 今週の予想.race_marks import RaceMarks
from 今週の予想.type_bets import STAR_POPULARITY, STAR_VALUE_LINE
from 今週の予想.type_marks import MATES, NOTES, popularities, star_of
from 今週の予想.unrated_numbers import unrated_numbers

#: 重賞特化予想の1点（3連複）に使う頭数。◎○▲ の3頭。
_HEADS = 3


class StakesMarks:
    """今までの予想の買い目（◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目）が出ない平地の重賞で、今までの印の代わりに付ける印。

    - ◎○▲: 重賞特化予想の順位（予想の結果の ``stakes_forecast``。3着以内の予想に、同じ重賞に同じ前走から来た馬の過去の実績を足した点の高い順）の
      1〜3位。重賞特化予想の3連複の1点（``StakesComboPick``）は、点の合計がいちばん高い3頭なので、ふつうはこの3頭になる。
    - ☆: ◎○▲ のほかで、``STAR_POPULARITY`` 番人気以下で期待値（直した1着の確率 × 単勝オッズ）が ``STAR_VALUE_LINE`` 以上の馬のうち、
      期待値がいちばん高い馬（今までの印の ☆ と同じ線。疑って 注 止まりにした馬は除く）。期待値を出せないレースは付けない。
    - △△: 順位の続きの2頭（☆ を除く）。
    - 注: そのさらに続きの ``NOTES`` 頭。
    - 消: 先に決めた 消（``DangerFirst.dangers``）。消 の馬と評価できない馬は、順位にも印にも入らない。
    順位が無い予想（前の版・木曜・前日）は、印は空（呼ぶ側が今までの印をそのまま使う）。
    ◎ の意味は「3着以内にいちばん来そうな馬」で、買い目は3連複と3連単（重賞の買い目）。◎ の単勝などの買い目は出さない（``buys_top`` は偽）。

    例: 順位が 4・1・7・2・9・5・3 で、9番が 8番人気・期待値 1.30 なら ◎4 ○1 ▲7 △2 △5 ☆9 注3。
    """

    def of(self, forecast: dict[str, Any], danger: DangerFirst | None = None) -> RaceMarks:
        danger = danger if danger is not None else DangerFirst.of(forecast)
        left_out = {*danger.dangers, *unrated_numbers(forecast)}
        ranked = [row for row in forecast.get("stakes_forecast") or () if int(row[HORSE_NO]) not in left_out]
        if not ranked:
            return RaceMarks()
        order = [int(row[HORSE_NO]) for row in ranked]
        heads = order[:_HEADS]
        values = corrected_values(forecast)
        popularity = popularities(forecast)
        star = star_of(values, popularity, (*heads, *left_out, *danger.held))
        rest = [number for number in order[_HEADS:] if number != star]
        spare = MATES + 1 - _HEADS
        notes = rest[spare:spare + NOTES]
        places = {number: place for place, number in enumerate(order, 1)}
        reasons = {heads[0]: _top_reason(ranked[0])}
        if star is not None:
            reasons[star] = (f"{popularity[star]}番人気で期待値 {values[star]:.2f}（重賞特化予想の ◎○▲ のほかで、"
                             f"{STAR_POPULARITY}番人気以下・期待値 {STAR_VALUE_LINE:.2f} 以上の馬の中でいちばん高い）")
        reasons.update({number: f"重賞特化予想の {places[number]}位（ひもの候補）" for number in notes})
        reasons.update({number: danger.reasons[number] for number in danger.dangers})
        return RaceMarks(heads[0], (*heads[1:], *rest[:spare]), star, danger.dangers, False, reasons, tuple(notes))


def _top_reason(row: dict[str, Any]) -> str:
    """◎ にした理由。点（3着以内の予想 ＋ 同じ前走の実績の補正）の中身を書く。"""
    base = f"重賞特化予想の1位（3着以内の予想 {row['score'] - row['adjustment']:.0%}"
    if not row["starts"]:
        return f"{base}。同じ重賞に同じ前走から来た馬の実績は無い）"
    return f"{base}。同じ重賞に同じ前走から来た馬は過去 {row['starts']}頭で、補正 {100 * row['adjustment']:+.2f} ポイント）"
