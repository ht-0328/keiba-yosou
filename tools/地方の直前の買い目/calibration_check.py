"""そろえた確率の確かめ（合計・範囲・勝つ確率 ≦ 3着以内の確率・順の不変）。"""

from __future__ import annotations

import pandas as pd

from .race_calibration import PLACES

#: 合計の許す誤差。
_TOLERANCE = 1e-4
#: 確かめの名前。
TOTAL_CHECK = "合計"
RANGE_CHECK = "範囲"
WIN_WITHIN_TOP3_CHECK = "勝つ確率が3着以内の確率以下"
ORDER_CHECK = "順の不変"


class CalibrationCheck:
    """``failed`` は、外れた確かめの名前の並び（全部通れば空）。そろえた値は、確かめに外れても捨てずに記録する（外れた名前を一緒に残す）。

    - 合計: 勝つ確率の合計が 1、3着以内の確率の合計が 3（頭数が 3 未満ならその頭数）。
    - 範囲: どの値も 0 以上 1 以下。
    - 勝つ確率が3着以内の確率以下: どの馬も、そろえた勝つ確率 ≦ そろえた3着以内の確率。
    - 順の不変: そろえる前と後で、馬の順（確率の大きい順）が同じ。
    """

    def failed(self, raw_win: pd.Series, raw_top3: pd.Series, win: pd.Series, top3: pd.Series) -> list[str]:
        places = float(min(PLACES, len(top3)))
        checks = {
            TOTAL_CHECK: abs(float(win.sum()) - 1.0) <= _TOLERANCE and abs(float(top3.sum()) - places) <= _TOLERANCE,
            RANGE_CHECK: bool(win.between(0, 1).all() and top3.between(0, 1).all()),
            WIN_WITHIN_TOP3_CHECK: bool((win <= top3 + _TOLERANCE).all()),
            ORDER_CHECK: self._same_order(raw_win, win) and self._same_order(raw_top3, top3),
        }
        return [name for name, passed in checks.items() if not passed]

    @staticmethod
    def _same_order(before: pd.Series, after: pd.Series) -> bool:
        """同じ値は同じ順位として、順位が全部同じか。"""
        return bool((before.rank(method="min", ascending=False) == after.rank(method="min", ascending=False)).all())
