"""買ったレースの並びから、成績を1行にまとめる（docs/01 の 7）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .obi_rules import OBI_YEN, UNIT_YEN

#: 開催日の引き直しの回数と、幅の端（90% の幅）。
_DRAWS, _LOW, _HIGH = 2000, 5, 95


class ResultSummary:
    """``bought``（列 ``date``・``cost``・``payout``・``hit_stake``・``hit_payout``・``chance``・``chance_blend``。時間の順）を数える。"""

    def __init__(self, seed: int = 20270101) -> None:
        self._seed = seed

    def row(self, bought: pd.DataFrame, target_races: int, years: float) -> dict[str, float]:
        cost, payout = bought["cost"].to_numpy(dtype=float), bought["payout"].to_numpy(dtype=float)
        obi = payout >= OBI_YEN
        single = obi & (bought["hit_stake"].to_numpy() == UNIT_YEN) & (bought["hit_payout"].to_numpy() >= OBI_YEN)
        low, high = self._band(bought)
        profit = np.cumsum(payout - cost)
        return {
            "対象のレース": target_races,
            "買ったレース": len(bought),
            "帯の回数": int(obi.sum()),
            "うち100円の帯": int(single.sum()),
            "うち複数口の帯": int(obi.sum() - single.sum()),
            "1年あたりの帯": round(obi.sum() / years, 2) if years else float("nan"),
            "帯の回数の見込み（合わせた確率）": round(float(bought["chance_blend"].sum()), 2),
            "的中したレース": int((payout > 0).sum()),
            "投資": int(cost.sum()),
            "払戻": int(payout.sum()),
            "回収率": round(payout.sum() / cost.sum(), 3) if cost.sum() else float("nan"),
            "90%の幅（下）": low,
            "90%の幅（上）": high,
            "最大の連敗": self._longest_miss(payout),
            "いちばん深い落ち込み": int((np.maximum.accumulate(np.maximum(profit, 0.0)) - profit).max()) if len(profit) else 0,
            "いちばん大きい払戻": int(payout.max()) if len(payout) else 0,
            "いちばん大きい払戻を除いた収支": int(payout.sum() - (payout.max() if len(payout) else 0) - cost.sum()),
            "いちばん大きい払戻を除いた回収率": round((payout.sum() - payout.max()) / cost.sum(), 3) if cost.sum() else float("nan"),
        }

    def _band(self, bought: pd.DataFrame) -> tuple[float, float]:
        days = bought.groupby("date")[["cost", "payout"]].sum().to_numpy(dtype=float)
        if len(days) < 2:
            return float("nan"), float("nan")
        draws = np.random.default_rng(self._seed).integers(0, len(days), size=(_DRAWS, len(days)))
        totals = days[draws].sum(axis=1)
        rates = totals[:, 1] / totals[:, 0]
        return round(float(np.percentile(rates, _LOW)), 3), round(float(np.percentile(rates, _HIGH)), 3)

    @staticmethod
    def _longest_miss(payout: np.ndarray) -> int:
        longest = run = 0
        for value in payout:
            run = 0 if value > 0 else run + 1
            longest = max(longest, run)
        return longest
