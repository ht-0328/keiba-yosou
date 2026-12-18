"""1レースの全頭の確率を、レース全体でつじつまが合うようにそろえる。"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: 3着以内に入る馬の数（頭数がこれより少ないレースは、頭数）。
PLACES = 3
#: 確率の対数を取るときの端（0 と 1 を避ける）。
_EDGE = 1e-6
#: 足す値を探す範囲と、半分に割る回数（幅 60 を 60 回割るので、誤差は十分に小さい）。
_SHIFT_RANGE = 30.0
_STEPS = 60


class RaceCalibration:
    """モデルは1頭ずつ確率を出すので、1レースの全頭を足しても、勝つ確率は 1 に、3着以内の確率は 3 にならない。
    ``win`` は、各馬の勝つ確率をその合計で割る（合計が 1 になる）。
    ``top3`` は、全馬に同じ値を対数オッズ（logit）に足して、合計が 3（頭数が 3 未満ならその頭数）になる値を、半分ずつ割って探す。
    どちらも馬の順は変えない。渡すのは1レースぶんで、確率の無い馬は入れない。

    例: 勝つ確率が 0.5・0.3・0.4（合計 1.2）なら、``win`` は 0.4167・0.25・0.3333。
    """

    def win(self, probabilities: pd.Series) -> pd.Series:
        values = probabilities.astype(float)
        total = float(values.sum())
        return values / total if total > 0 else values

    def top3(self, probabilities: pd.Series, places: int = PLACES) -> pd.Series:
        values = probabilities.astype(float).clip(_EDGE, 1 - _EDGE)
        target = float(min(places, len(values)))
        if len(values) <= places:
            return pd.Series(1.0, index=probabilities.index)
        logits = np.log(values / (1 - values)).to_numpy()
        low, high = -_SHIFT_RANGE, _SHIFT_RANGE
        for _ in range(_STEPS):
            middle = (low + high) / 2
            low, high = (middle, high) if self._total(logits, middle) < target else (low, middle)
        return pd.Series(self._shifted(logits, (low + high) / 2), index=probabilities.index)

    @classmethod
    def _total(cls, logits: np.ndarray, shift: float) -> float:
        return float(cls._shifted(logits, shift).sum())

    @staticmethod
    def _shifted(logits: np.ndarray, shift: float) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(logits + shift)))
