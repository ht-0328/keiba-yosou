"""買う時刻の断面を読む所（odds._raw）の代わり。決めたレースだけ、断面を「届いていた発表」のものに差し替える。ほかのレースは、元のまま返す。

- 決めた方式の形の分（K14 か K12）: 届いていた発表の断面にする。古さ（odds.live の age）が「買う時刻（発走の 10 分前・8 分前）より何分前の発表か」になるように、
  minutes_before には、発走の何分前の発表かに「形の分 − 買う時刻の分」を足した値を入れる（決めた方式の部品は、age = minutes_before − 形の分 で数える）。
- ほかの分（ばんえいが動きを見るのに使う K30 など）: 届いていた発表より新しい発表なら、届いていた発表の断面にする（届いていた発表より新しいものは、材料にも使わない）。
- 届いていた発表が分からないレースは、断面を無くす（そのレースの判断は、あとで「分からない」に置き換える）。
- 馬連の時系列（0B42）は、決めたレースの分を落とす。届いていた馬連の発表は調べていないので、買う時刻に届いていなかった分を使わないため（決めた方式は、馬連の時系列が無いレースでは見積もりを使う）。
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

import places  # noqa: F401
import odds

SPEC, FINAL = "0B41", "final"
Reader = Callable[[str, str, str, str], pd.DataFrame]


class ArrivedOdds:
    """``rows`` は、差し替えるレースの表（race_id・known・minutes_before・raw）。``model`` は形の分（14・12）、``buy`` は買う時刻の分（10・8）。"""

    def __init__(self, original: Reader, rows: pd.DataFrame, model: int, buy: int) -> None:
        self._original, self._label, self._shift = original, f"K{model}", model - buy
        self._races = set(rows["race_id"])
        self._known = rows[rows["known"]].set_index("race_id")[["minutes_before", "raw"]].astype({"minutes_before": int})

    def __call__(self, spec: str, target: str, period: str, which: str) -> pd.DataFrame:
        table = self._original(spec, target, period, which)
        if which == FINAL:
            return table
        mine = table["race_id"].isin(self._races)
        if spec != SPEC:
            return table[~mine].reset_index(drop=True)
        swapped = self._main(set(odds.races(target, period)["race_id"])) if which == self._label else self._capped(table[mine])
        return pd.concat([table[~mine], swapped[list(table.columns)]], ignore_index=True).sort_values("race_id").reset_index(drop=True)

    def _main(self, listed: set[str]) -> pd.DataFrame:
        """形の分の断面: 届いていた発表の断面（分かるレースのうち、その対象・期間のもの）。"""
        rows = self._known[self._known.index.isin(listed)].reset_index()
        return rows.assign(which=self._label, minutes_before=rows["minutes_before"] + self._shift)

    def _capped(self, rows: pd.DataFrame) -> pd.DataFrame:
        """ほかの分の断面: 届いていた発表より新しければ、届いていた発表の断面にする。分からないレースは落とす。"""
        rows = rows[rows["race_id"].isin(self._known.index)].copy()
        arrived = self._known.loc[rows["race_id"]]
        newer = rows["minutes_before"].to_numpy() < arrived["minutes_before"].to_numpy()
        rows.loc[newer, "raw"] = arrived["raw"].to_numpy()[newer]
        rows.loc[newer, "minutes_before"] = arrived["minutes_before"].to_numpy()[newer]
        return rows
