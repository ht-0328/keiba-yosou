"""レースの型ごとの印: 型の狙いに合わせて ◎○▲△ を付け直す。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from 今週の予想.corrected_win import by_probability
from 今週の予想.forecast_columns import PUBLIC_RULE
from 今週の予想.race_type import CONFIDENT, UPSET, RaceType
from 今週の予想.type_bets import upset_tickets

#: 付ける印（良い順。5頭まで）。
MARKS: tuple[str, ...] = ("◎", "○", "▲", "△", "△")
#: 印ごとの理由（型 → ◎ の理由）。通知の ◎ の行に添える。
TOP_REASONS: dict[str, str] = {
    CONFIDENT: "勝つ確率がいちばん高い",
    UPSET: "高配当の馬単で1着にいちばん多く入る",
}
#: 混戦と、荒れるで高配当の馬単が無いときの ◎ の理由。
VALUE_REASON = "単勝 30倍以下の馬の中で期待値がいちばん高い"


class TypeMarks:
    """型ごとの馬の並び（良い順）に ``MARKS`` を付ける。型を判定できないレースは空（前からの印をそのまま使う）。

    - 自信あり: 勝つ確率（直した1着の確率）の高い順。◎ が1着、○ が相手。
    - 混戦: ◎ = 期待値1位の馬（公開ルールの直した ◎）。○▲△ は ◎ を除いた勝つ確率の高い順（馬単の相手）。
    - 荒れる: 荒れる型の馬単の組の中で、1着に多く入る馬の順（同じ数なら組に入る回数、その次に勝つ確率の順）。組が無ければ混戦と同じ並び。

    例: 混戦で、期待値1位が 5番、勝つ確率の順が 3・5・8・11・2 なら、◎5 ○3 ▲8 △11 △2。
    """

    def of(self, forecast: dict[str, Any], race_type: RaceType) -> dict[int, str]:
        """馬番 → 印。"""
        return dict(zip(self.order(forecast, race_type), MARKS))

    def order(self, forecast: dict[str, Any], race_type: RaceType) -> list[int]:
        if not race_type.judged:
            return []
        if race_type.kind == CONFIDENT:
            return by_probability(forecast)
        if race_type.kind == UPSET and upset_tickets(forecast):
            return self._upset_order(forecast)
        return self._value_order(forecast)

    def top_reason(self, forecast: dict[str, Any], race_type: RaceType) -> str:
        """◎ にした理由（通知の ◎ の行に添える）。"""
        if race_type.kind == UPSET and not upset_tickets(forecast):
            return VALUE_REASON
        return TOP_REASONS.get(race_type.kind or "", VALUE_REASON)

    @staticmethod
    def _value_order(forecast: dict[str, Any]) -> list[int]:
        """期待値1位の馬を先頭に、残りを勝つ確率の高い順。期待値1位の馬を決められなければ、勝つ確率の高い順。"""
        ranked = by_probability(forecast)
        top = (forecast.get(PUBLIC_RULE) or {}).get("top")
        if top is None:
            return ranked
        return [int(top), *(number for number in ranked if number != int(top))]

    @staticmethod
    def _upset_order(forecast: dict[str, Any]) -> list[int]:
        """荒れる型の馬単の組で、1着に入る回数の多い順（次に、組に入る回数の多い順、勝つ確率の高い順）。"""
        combos = [[int(number) for number in ticket["horses"]] for ticket in upset_tickets(forecast)]
        first = Counter(combo[0] for combo in combos)
        seen = Counter(number for combo in combos for number in combo)
        rank = {number: place for place, number in enumerate(by_probability(forecast))}
        return sorted(seen, key=lambda number: (-first[number], -seen[number], rank.get(number, len(rank))))
