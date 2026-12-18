"""重賞の買い目を、型と別に判定するための材料（消 を決める材料）がそろっているかを見る。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import DANGER_SCORE, HORSE_NO
from 今週の予想.top3_view import priced_horses

#: 足りない材料の言い方。
NO_DANGER_MODEL = "危険な人気馬の予想が無い"
NO_PLACE_ODDS = "単勝と複勝のオッズがそろう馬がいない"


class StakesMaterials:
    """重賞の買い目（``StakesComboPick``）は、消 の馬を含む組を買わない。型を判定できないレースで重賞の買い目だけを出すには、
    消 を決める材料（``DangerFirst`` が使う、危険な人気馬の予想の危険度と、複勝オッズ）がそろっていなければならない。
    そろっていないのに出すと、消 にするはずの馬を含む組をそのまま買ってしまう。

    ``lack`` は足りない材料の言い方（そろっていれば空）。

    例: 危険度が全頭で欠けている予想は「危険な人気馬の予想が無い」。
    """

    def lack(self, forecast: dict[str, Any]) -> str:
        horses = [horse for horse in forecast.get("horses") or [] if horse.get(HORSE_NO) is not None]
        lacks = []
        if not any(_is_number(horse.get(DANGER_SCORE)) for horse in horses):
            lacks.append(NO_DANGER_MODEL)
        if not priced_horses(forecast):
            lacks.append(NO_PLACE_ODDS)
        return "・".join(lacks)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
