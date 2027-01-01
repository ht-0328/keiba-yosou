"""レースごとの値の平均と、開催日を単位に引き直した幅・片側の p 値。"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: 引き直しの回数と乱数の種（毎回同じ結果になるように固定）。
_DRAWS, _SEED = 4000, 20270101


def day_mean_interval(values: np.ndarray, days: np.ndarray) -> dict[str, float]:
    """``values``（1レースに1つ）の平均、開催日ごとにまとめて引き直した 90% の幅、平均が 0 以下になった引き直しの割合（片側の p 値）。

    同じ日のレースは馬場や天気が共通なので、レースではなく開催日を単位に引き直す。
    """
    by_day = pd.DataFrame({"day": days, "value": values}).groupby("day")["value"].agg(["sum", "count"]).to_numpy(dtype=np.float64)
    picks = np.random.default_rng(_SEED).integers(0, len(by_day), size=(_DRAWS, len(by_day)))
    means = by_day[picks, 0].sum(axis=1) / by_day[picks, 1].sum(axis=1)
    return {
        "レース": int(len(values)),
        "平均": float(np.mean(values)),
        "90%の幅（下）": float(np.percentile(means, 5)),
        "90%の幅（上）": float(np.percentile(means, 95)),
        "片側のp": float(max((means <= 0).mean(), 1.0 / _DRAWS)),
    }


def day_ratio_interval(top: np.ndarray, bottom: np.ndarray, days: np.ndarray) -> dict[str, float]:
    """``top`` の合計 ÷ ``bottom`` の合計（例: 払戻 ÷ 投資）と、開催日ごとにまとめて引き直した 90% の幅。"""
    by_day = pd.DataFrame({"day": days, "top": top, "bottom": bottom}).groupby("day")[["top", "bottom"]].sum().to_numpy(dtype=np.float64)
    picks = np.random.default_rng(_SEED).integers(0, len(by_day), size=(_DRAWS, len(by_day)))
    ratios = by_day[picks, 0].sum(axis=1) / np.maximum(by_day[picks, 1].sum(axis=1), 1e-12)
    return {
        "比": float(np.sum(top) / max(float(np.sum(bottom)), 1e-12)),
        "90%の幅（下）": float(np.percentile(ratios, 5)),
        "90%の幅（上）": float(np.percentile(ratios, 95)),
    }
