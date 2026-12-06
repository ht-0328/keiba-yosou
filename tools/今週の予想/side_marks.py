"""型ごとの印（◎○▲△）の付かなかった馬に、前からの決まりで ☆・注・消 を足す。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from 今週の予想.forecast_columns import HORSE_NO, IS_DANGER, MARK, MARK_REASON, MARKET_TOP3, PLACE_VALUE, POPULARITY, PROBABILITY, UNRATED, UPDOWN
from 今週の予想.mark_rule import NO_MARK, NOTE_MARK, OUT_MARK, VALUE_MARK, MarkRule

#: 足す印（通知に並べる順）。
SIDE_MARKS: tuple[str, ...] = (VALUE_MARK, NOTE_MARK, OUT_MARK)
#: ☆・注 を選ぶのに使う、馬ごとの数の列（予想の JSON の馬の鍵と同じ名前）。
_NUMBERS: tuple[str, ...] = (POPULARITY, PLACE_VALUE, UPDOWN, MARKET_TOP3, PROBABILITY)


class SideMarks:
    """``of`` は 馬番 → （印, 理由）。☆・注・消 の順に並べて返す。型の印が付いた馬には足さない（型の印を優先する）。

    - 消: 予想が危険な人気馬とした馬（予想の JSON の印が 消 で、``is_danger`` が真）。理由は予想の JSON の ``mark_reason``。
    - ☆・注: 型の印も 消 も付かなかった馬に、前からの印と同じ決まり（``MarkRule.mark_value_and_note``）で付ける。☆ は穴馬
      （人気馬の範囲より下の人気）の中で複勝の期待値がいちばん高い馬（候補がいれば毎レース）、注 は市場の見立てより来ると見る度合いが
      いちばん大きい馬（正のときだけ）。
    型ごとの買い目は ☆・注・消 を使わないので、どれも表示だけ（前からの印の買い目には関わらない）。

    例: 型の印が ◎5 ○3 ▲8 △11 △2 で、予想の 消 が 3（型の印が付いている）なら、消 は出さない。残りの馬のうち穴馬で複勝の期待値が
    いちばん高い 13 が ☆、市場の見立てより来ると見る度合いがいちばん大きい 7 が 注。
    """

    def of(self, forecast: dict[str, Any], marks: dict[int, str]) -> dict[int, tuple[str, str]]:
        """``marks`` は型ごとの印（馬番 → ◎○▲△）。"""
        table = self._table(forecast, marks)
        if table.empty:
            return {}
        MarkRule().mark_value_and_note(table)
        found = {int(row[HORSE_NO]): (str(row[MARK]), self._reason(row)) for _, row in table.iterrows() if row[MARK] in SIDE_MARKS}
        return {number: found[number] for mark in SIDE_MARKS for number in found if found[number][0] == mark}

    @staticmethod
    def caution(forecast: dict[str, Any], marks: dict[int, str]) -> str:
        """予想が危険な人気馬とした馬に型の印が付いているときの1行（型の印を優先して 消 にしないので、隠さずに知らせる）。無ければ空。

        例: 型の印が ○ の 11 が危険な人気馬なら「注意: ○ 11 は、人気馬の予想では危険な人気馬（型の印を優先して、消 にしていない）」。
        """
        dangers = [int(horse[HORSE_NO]) for horse in forecast.get("horses") or []
                   if horse.get(HORSE_NO) is not None and horse.get(MARK) == OUT_MARK and bool(horse.get(IS_DANGER))]
        marked = [number for number in dangers if number in marks]
        if not marked:
            return ""
        return f"注意: {marks[marked[0]]} {marked[0]} は、人気馬の予想では危険な人気馬（型の印を優先して、消 にしていない）"

    @staticmethod
    def _table(forecast: dict[str, Any], marks: dict[int, str]) -> pd.DataFrame:
        """馬番のある全頭の表。印は、型の印 → 危険な人気馬の 消 → 無印 の順に決めておく（☆・注 は無印の馬から選ぶ）。"""
        rows = []
        for horse in forecast.get("horses") or []:
            if horse.get(HORSE_NO) is None:
                continue
            number = int(horse[HORSE_NO])
            danger = number not in marks and horse.get(MARK) == OUT_MARK and bool(horse.get(IS_DANGER))
            rows.append({HORSE_NO: number, MARK: marks.get(number, OUT_MARK if danger else NO_MARK),
                         MARK_REASON: str(horse.get(MARK_REASON) or "") if danger else "", UNRATED: bool(horse.get(UNRATED)),
                         **{column: _number(horse.get(column)) for column in _NUMBERS}})
        return pd.DataFrame(rows)

    @staticmethod
    def _reason(row: pd.Series) -> str:
        """印の理由。☆ は型ごとの買い目の相手に入らないので、前からの印の「買い目の相手に入れる・入れない」は書かない。"""
        if row[MARK] == VALUE_MARK:
            return f"穴馬（{row[POPULARITY]:.0f}番人気）の中で複勝の期待値がいちばん高い（{row[PLACE_VALUE]:.2f}）"
        return str(row[MARK_REASON])


def _number(value: Any) -> float:
    """数ならその値、無ければ欠損値。"""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float("nan")
