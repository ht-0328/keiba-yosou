"""重賞特化予想の印: 重賞特化予想の順位（``StakesForecast``）の1位を軸の ◎、2〜7位をその相手（○▲△△注注。大穴は ☆）、先に決めた 消。"""

from __future__ import annotations

from typing import Any

from 今週の予想.corrected_win import corrected_values
from 今週の予想.danger_first import DangerFirst
from 今週の予想.longshot_odds import LONGSHOT_ODDS_WORDS, win_odds
from 今週の予想.race_marks import RaceMarks
from 今週の予想.mark_rule import NOTE_MARK, TOP_MARK, VALUE_MARK
from 今週の予想.stakes_forecast import SIGNS, marked_order
from 今週の予想.type_bets import STAR_VALUE_LINE
from 今週の予想.type_marks import MATES, odds_words, popularities, star_of
from 今週の予想.unrated_numbers import unrated_numbers

#: 重賞特化予想の1点（3連複）に使う頭数。◎○▲ の3頭。
_HEADS = 3


class StakesMarks:
    """今までの予想の買い目（◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目）が出ない平地の重賞で、今までの印の代わりに付ける印。

    印を付けるのは、重賞特化予想の順位（予想の結果の ``stakes_forecast``。3着以内の予想に、同じ重賞に同じ前走から来た馬の過去の実績を足した点の
    高い順）の上から7頭（``marked_order``）。重賞の買い目（``StakesComboPick``）は、この7頭だけで組むので、印と買い目は食い違わない。

    - ◎: 順位1位。軸の馬。重賞の買い目は、どの組もこの馬を含む。
    - ○▲: 順位 2・3位。重賞特化予想の3連複の1点は、ふつう ◎○▲ の3頭になる。
    - ☆: 順位 4〜7位のうち、大穴（単勝 ``longshot_odds.LONGSHOT_ODDS`` 倍以上）で期待値（直した1着の確率 × 単勝オッズ）が
      ``STAR_VALUE_LINE`` 以上の馬の中で、期待値がいちばん高い馬（今までの印の ☆ と同じ線。疑って 注 止まりにした馬は除く）。
      相手の中の大穴。いなければ付けない。
    - △△: 順位 4〜7位の、☆ を除いた上から2頭。
    - 注: 順位 4〜7位の残り（☆ がいれば1頭、いなければ2頭）。
    - 消: 先に決めた 消（``DangerFirst.dangers``）。消 の馬と評価できない馬は、順位にも印にも入らない。
    順位が無い予想（前の版・木曜・前日）は、印は空（呼ぶ側が今までの印をそのまま使う）。
    重賞の型で作った順位（``StakesSignForecast``。予想の結果に ``stakes_signs`` がある）は、順位の行に付いている印（◎・○▲△△・☆・注）を
    そのまま写し、消 は型の 消 にする（今までの予想の 消 は使わない）。
    ◎ の意味は「3着以内にいちばん来そうな馬」で、買い目は3連複と3連単（重賞の買い目）。◎ の単勝などの買い目は出さない（``buys_top`` は偽）。

    例: 順位が 4・1・7・2・9・5・3・8 で、9番が単勝 25倍・期待値 1.30 なら ◎4 ○1 ▲7 △2 △5 ☆9 注3（8番は無印）。
    """

    def of(self, forecast: dict[str, Any], danger: DangerFirst | None = None) -> RaceMarks:
        if forecast.get(SIGNS):
            return _sign_marks(forecast)
        danger = danger if danger is not None else DangerFirst.of(forecast)
        order = marked_order(forecast, {*danger.dangers, *unrated_numbers(forecast)})
        if not order:
            return RaceMarks()
        heads, tail = order[:_HEADS], order[_HEADS:]
        values = corrected_values(forecast)
        popularity = popularities(forecast)
        odds = win_odds(forecast)
        star = star_of(values, odds, (*(number for number in odds if number not in tail), *danger.held))
        rest = [number for number in tail if number != star]
        spare = MATES + 1 - _HEADS
        notes = rest[spare:]
        places = {number: place for place, number in enumerate(order, 1)}
        reasons = {heads[0]: _top_reason(forecast, heads[0])}
        if star is not None:
            reasons[star] = (f"{odds_words(star, odds, popularity)}で期待値 {values[star]:.2f}（◎ の相手のうち、{LONGSHOT_ODDS_WORDS}・"
                             f"期待値 {STAR_VALUE_LINE:.2f} 以上の馬の中でいちばん高い）")
        reasons.update({number: f"重賞特化予想の {places[number]}位（◎ の相手）" for number in notes})
        reasons.update({number: danger.reasons[number] for number in danger.dangers})
        return RaceMarks(heads[0], (*heads[1:], *rest[:spare]), star, danger.dangers, False, reasons, tuple(notes))


def _sign_marks(forecast: dict[str, Any]) -> RaceMarks:
    """重賞の型で作った順位（``StakesSignForecast``）の印。印は順位の行に付いている（◎・○▲△△・☆・注）ので、そのまま写す。
    消 は型の 消（人気馬で危険の合図の多い馬）で、今までの予想の 消 は使わない。"""
    signs = forecast[SIGNS]
    rows = {int(row["horse_no"]): row for row in forecast["stakes_forecast"][:len(marked_order(forecast, ()))]}
    top = next((number for number, row in rows.items() if row["mark"] == TOP_MARK), None)
    if top is None:
        return RaceMarks()
    star = next((number for number, row in rows.items() if row["mark"] == VALUE_MARK), None)
    notes = tuple(number for number, row in rows.items() if row["mark"] == NOTE_MARK)
    mates = tuple(number for number, row in rows.items() if number not in (top, star, *notes))
    reasons = {top: (f"{signs['name']} の型で補正した1着の確率が1位（軸。市場 {rows[top]['base_win']:.0%} → {rows[top]['win']:.0%}。"
                     f"勝ち馬の型 {rows[top]['win_signs']}個・危険の合図 {rows[top]['danger_signs']}個）")}
    if star is not None:
        reasons[star] = f"{signs['name']} の穴の型に当てはまる人気薄（{rows[star]['signs']}）"
    reasons.update({number: f"{signs['name']} の型で補正した3着以内の確率が、◎ と相手の次（{rows[number]['score']:.0%}）" for number in notes})
    reasons.update({int(row["horse_no"]): row["reason"] for row in signs["dropped"]})
    return RaceMarks(top, mates, star, tuple(int(row["horse_no"]) for row in signs["dropped"]), False, reasons, notes)


def _top_reason(forecast: dict[str, Any], top: int) -> str:
    """◎ にした理由。点（3着以内の予想 ＋ 同じ前走の実績の補正）の中身を書く。"""
    row = next(row for row in forecast["stakes_forecast"] if int(row["horse_no"]) == top)
    base = f"重賞特化予想の1位（軸。3着以内の予想 {row['score'] - row['adjustment']:.0%}"
    if not row["starts"]:
        return f"{base}。同じ重賞に同じ前走から来た馬の実績は無い）"
    return f"{base}。同じ重賞に同じ前走から来た馬は過去 {row['starts']}頭で、補正 {100 * row['adjustment']:+.2f} ポイント）"
