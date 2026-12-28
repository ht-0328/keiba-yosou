"""買う時刻の断面を読む所（odds._raw）の代わり。これから判断する1レースの断面を、手元に届いている発表から作って足す。ほかのレースは、元のまま返す。

並行記録の「届いた分の版」（parallel/arrived_odds.py）と同じ決まり:
- 決めた方式の形の分（K14）: 届いていた発表の断面。古さ（odds.live の age）が「買う時刻（発走の 10 分前）より何分前の発表か」になるように、
  minutes_before には、発走の何分前の発表かに「形の分 − 買う時刻の分」を足した値を入れる。
- ほかの分（ばんえいが動きを見るのに使う K30 など）: その時刻までの発表のうち、いちばん新しいもの（届いていた発表より新しいものは無い）。
- 馬連の時系列（0B42）は使わない（発走前に取っていない。決めた方式は、馬連の時系列の無いレースでは見積もりを使う）。
- 届いている発表が無いレースは、断面が無いまま（対象ごとの方式が、代替の買い目か見送りにする）。
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

import live_places
import odds
import raw_odds
from arrival import Arrival

SPEC, FINAL = "0B41", "final"
COLUMNS = ["race_id", "which", "minutes_before", "raw"]
Reader = Callable[[str, str, str, str], pd.DataFrame]


class LiveOdds:
    def __init__(self, original: Reader, race_id: str, arrival: Arrival | None, model: int = live_places.MODEL_MINUTES, buy: int = live_places.BUY_MINUTES) -> None:
        self._original, self._race, self._arrival = original, race_id, arrival
        self._label, self._shift = f"K{model}", model - buy

    def __call__(self, spec: str, target: str, period: str, which: str) -> pd.DataFrame:
        table = self._original(spec, target, period, which)
        table = table[table["race_id"] != self._race]
        if spec != SPEC or which == FINAL or self._arrival is None or self._race not in set(odds.races(target, period)["race_id"]):
            return table.reset_index(drop=True)
        row = self._row(which)
        if row is None:
            return table.reset_index(drop=True)
        return pd.concat([table, pd.DataFrame([row], columns=COLUMNS)[list(table.columns)]], ignore_index=True).sort_values("race_id").reset_index(drop=True)

    def _row(self, which: str) -> tuple | None:
        found = self._arrival
        if which == self._label:
            return self._race, which, found.minutes_before + self._shift, found.raw
        chosen = raw_odds.choose(list(found.records), found.post, (int(which[1:]),)).get(which)
        return None if chosen is None else (self._race, which, found.post - chosen[0], chosen[1])


def install(race_id: str, arrival: Arrival | None, buy: int = live_places.BUY_MINUTES) -> None:
    """このプロセスの、買う時刻の断面を読む所を差し替える。"""
    odds._raw = LiveOdds(odds._raw, race_id, arrival, buy=buy)
