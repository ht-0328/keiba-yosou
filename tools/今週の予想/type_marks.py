"""レースの型ごとの印: 買うものに合わせて ◎○▲△ を付け直す（単勝で勝負するレースは勝つ馬、組だけを買うレースは買う組の馬）。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from 今週の予想.corrected_win import by_probability
from 今週の予想.forecast_columns import PUBLIC_RULE
from 今週の予想.race_type import CONFIDENT, RaceType
from 今週の予想.type_bets import EXACTA, WIN

#: 付ける印（良い順。5頭まで）。
MARKS: tuple[str, ...] = ("◎", "○", "▲", "△", "△")
#: ◎ にした理由（通知の ◎ の行に添える）。
CONFIDENT_REASON = "勝つ確率がいちばん高い"
VALUE_REASON = "単勝 30倍以下の馬の中で期待値がいちばん高い"
EXACTA_REASON = "高配当の馬単で1着にいちばん多く入る"
COMBO_REASON = "買う組にいちばん多く入る（同じ数なら勝つ確率の高い馬）"
#: 精算の点（券種の名前, 組番, 金額）の並び。
_Tickets = Sequence[tuple[str, str, int]]


class TypeMarks:
    """印は、そのレースで買うものに合わせて付ける（言うことと買うものを食い違わせない）。型を判定できないレースは空（前からの印をそのまま使う）。

    - 自信あり: 勝つ確率（直した1着の確率）の高い順。◎ が1着、○ が相手（買い目は馬単 ◎→○）。
    - 単勝で勝負するレース（混戦で ◎ の期待値が線以上）と、何も買わないレース: ◎ = 期待値1位の馬（単勝 30倍以下。単勝を買う馬）。
      ○▲△ は ◎ を除いた勝つ確率の高い順（馬単の相手）。
    - 組だけを買うレース（荒れるの高配当の馬単、混戦・荒れるに足す高配当のワイド・3連複だけのレース）: 単勝で勝負しないので、勝つ馬ではなく、
      買う組の馬に付ける。馬単の1着に多く入る馬の順、同じ数なら組に入る回数の多い順、その次に勝つ確率の高い順。

    ``tickets`` は、そのレースで買う点（``TypeBets.tickets``）。

    例: 混戦で、期待値1位が 5番、勝つ確率の順が 3・5・8・11・2 で、単勝 5 と馬単を買うなら、◎5 ○3 ▲8 △11 △2。
    同じレースで買うのが 3連複 3-8-11 の1点だけなら、◎3 ○8 ▲11（買う組の馬を、勝つ確率の高い順）。
    """

    def of(self, forecast: dict[str, Any], race_type: RaceType, tickets: _Tickets = ()) -> dict[int, str]:
        """馬番 → 印。"""
        return dict(zip(self.order(forecast, race_type, tickets), MARKS))

    def order(self, forecast: dict[str, Any], race_type: RaceType, tickets: _Tickets = ()) -> list[int]:
        if not race_type.judged:
            return []
        if race_type.kind == CONFIDENT:
            return by_probability(forecast)
        if self._only_combos(tickets):
            return self._combo_order(forecast, tickets)
        return self._value_order(forecast)

    def top_reason(self, forecast: dict[str, Any], race_type: RaceType, tickets: _Tickets = ()) -> str:
        """◎ にした理由（通知の ◎ の行に添える）。"""
        if race_type.kind == CONFIDENT:
            return CONFIDENT_REASON
        if not self._only_combos(tickets):
            return VALUE_REASON
        return EXACTA_REASON if any(ticket_type == EXACTA for ticket_type, _, _ in tickets) else COMBO_REASON

    @staticmethod
    def _only_combos(tickets: _Tickets) -> bool:
        """買い目があって、単勝を買わない（組だけを買う）レースか。"""
        return bool(tickets) and not any(ticket_type == WIN for ticket_type, _, _ in tickets)

    @staticmethod
    def _value_order(forecast: dict[str, Any]) -> list[int]:
        """期待値1位の馬を先頭に、残りを勝つ確率の高い順。期待値1位の馬を決められなければ、勝つ確率の高い順。"""
        ranked = by_probability(forecast)
        top = (forecast.get(PUBLIC_RULE) or {}).get("top")
        if top is None:
            return ranked
        return [int(top), *(number for number in ranked if number != int(top))]

    @staticmethod
    def _combo_order(forecast: dict[str, Any], tickets: _Tickets) -> list[int]:
        """買う組の馬を、馬単の1着に入る回数の多い順（次に、組に入る回数の多い順、勝つ確率の高い順）。"""
        combos = [(ticket_type, [int(combo[index:index + 2]) for index in range(0, len(combo), 2)]) for ticket_type, combo, _ in tickets]
        first = Counter(horses[0] for ticket_type, horses in combos if ticket_type == EXACTA)
        seen = Counter(number for _, horses in combos for number in horses)
        rank = {number: place for place, number in enumerate(by_probability(forecast))}
        return sorted(seen, key=lambda number: (-first[number], -seen[number], rank.get(number, len(rank))))
