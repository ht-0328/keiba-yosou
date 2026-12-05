"""回収率の推定幅（開催日を単位にしたブートストラップ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd


class BootstrapInterval:
    """回収率の推定幅を、開催日を単位に選び直して（ブートストラップ）出す。

    同じ日のレースは馬場や天気が共通なので、1点ずつではなく開催日ごとにまとめて選び直す。
    例: 90% の幅が 95%〜118% なら、「たまたまの当たり外れを考えると、回収率はおおよそこの範囲」という意味。
    研究「既存モデルの改善」の同じ名前の部品と同じ決まり（回数 2000・90%・乱数の種は固定）。
    """

    def __init__(self, rounds: int = 2000, confidence: float = 0.90, seed: int = 20260924) -> None:
        self._rounds = rounds
        self._confidence = confidence
        self._seed = seed

    def of(self, day: pd.Series, stake: pd.Series, payout: pd.Series) -> tuple[float, float]:
        """（下限, 上限）。回収率（払戻 ÷ 賭け金）の値で返す。買った点が無ければ（NaN, NaN）。"""
        by_day = pd.DataFrame({"day": day.to_numpy(), "stake": stake.to_numpy(), "payout": payout.to_numpy()})
        totals = by_day.groupby("day")[["stake", "payout"]].sum()
        if totals["stake"].sum() <= 0:
            return float("nan"), float("nan")
        picks = self._picks(len(totals))
        return self._ends(self._rates(totals["stake"], totals["payout"], picks))

    def difference(self, day: pd.Series, stake: pd.Series, payout: pd.Series, other_stake: pd.Series, other_payout: pd.Series) -> tuple[float, float]:
        """2つの買い方の回収率の差（``other`` の回収率 − もとの回収率）の（下限, 上限）。行は同じレース（同じ ``day``）の2つの買い方。

        同じ開催日の並びを選び直して両方を数えるので、同じ日の当たり外れは差から消える。幅が 0 をまたげば、差は偶然と区別できない。
        どちらかに買った点が無ければ（NaN, NaN）。
        """
        by_day = pd.DataFrame({"day": day.to_numpy(), "stake": stake.to_numpy(), "payout": payout.to_numpy(),
                               "other_stake": other_stake.to_numpy(), "other_payout": other_payout.to_numpy()})
        totals = by_day.groupby("day")[["stake", "payout", "other_stake", "other_payout"]].sum()
        if totals["stake"].sum() <= 0 or totals["other_stake"].sum() <= 0:
            return float("nan"), float("nan")
        picks = self._picks(len(totals))
        base = self._rates(totals["stake"], totals["payout"], picks)
        return self._ends(self._rates(totals["other_stake"], totals["other_payout"], picks) - base)

    def _picks(self, days: int) -> np.ndarray:
        """選び直した開催日の番号（回数 × 開催日の数）。乱数の種が同じなので、同じ日数なら毎回同じ並びになる。"""
        return np.random.default_rng(self._seed).integers(0, days, size=(self._rounds, days))

    @staticmethod
    def _rates(stake: pd.Series, payout: pd.Series, picks: np.ndarray) -> np.ndarray:
        """選び直した1回ごとの回収率（賭け金が 0 の回は NaN）。"""
        stakes = stake.to_numpy()[picks].sum(axis=1)
        payouts = payout.to_numpy()[picks].sum(axis=1)
        return payouts / np.where(stakes > 0, stakes, np.nan)

    def _ends(self, values: np.ndarray) -> tuple[float, float]:
        """値の並びの、両端を同じだけ落とした（下限, 上限）。"""
        tail = (1.0 - self._confidence) / 2.0
        return float(np.nanquantile(values, tail)), float(np.nanquantile(values, 1.0 - tail))
