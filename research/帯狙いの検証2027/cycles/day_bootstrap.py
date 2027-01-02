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


def day_slope_interval(x: np.ndarray, y: np.ndarray, days: np.ndarray) -> dict[str, float]:
    """``y`` を ``x`` に回帰した傾き（最小二乗）と、開催日ごとにまとめて引き直した 90% の幅、傾きが 0 以下になった割合（片側の p 値）。"""
    sums = pd.DataFrame({"day": days, "n": 1.0, "x": x, "y": y, "xx": x * x, "xy": x * y}).groupby("day")[["n", "x", "y", "xx", "xy"]].sum().to_numpy(dtype=np.float64)
    picks = np.random.default_rng(_SEED).integers(0, len(sums), size=(_DRAWS, len(sums)))
    drawn = sums[picks].sum(axis=1)
    slopes = _slope(drawn)
    return {
        "レース": int(len(x)),
        "傾き": float(_slope(sums.sum(axis=0)[None, :])[0]),
        "90%の幅（下）": float(np.percentile(slopes, 5)),
        "90%の幅（上）": float(np.percentile(slopes, 95)),
        "片側のp": float(max((slopes <= 0).mean(), 1.0 / _DRAWS)),
    }


def _slope(sums: np.ndarray) -> np.ndarray:
    """（n, Σx, Σy, Σxx, Σxy）の行ごとの、最小二乗の傾き。"""
    count, x, y, xx, xy = sums.T
    return (xy - x * y / count) / np.maximum(xx - x * x / count, 1e-18)


def day_ratio_gap_interval(top_a: np.ndarray, bottom_a: np.ndarray, top_b: np.ndarray, bottom_b: np.ndarray, days: np.ndarray) -> dict[str, float]:
    """（a の合計の比）−（b の合計の比）と、開催日ごとにまとめて引き直した 90% の幅、差が 0 以下になった割合（片側の p 値）。"""
    sums = pd.DataFrame({"day": days, "ta": top_a, "ba": bottom_a, "tb": top_b, "bb": bottom_b}).groupby("day")[["ta", "ba", "tb", "bb"]].sum().to_numpy(dtype=np.float64)
    picks = np.random.default_rng(_SEED).integers(0, len(sums), size=(_DRAWS, len(sums)))
    drawn = sums[picks].sum(axis=1)
    gaps = drawn[:, 0] / np.maximum(drawn[:, 1], 1e-12) - drawn[:, 2] / np.maximum(drawn[:, 3], 1e-12)
    total = sums.sum(axis=0)
    return {
        "差": float(total[0] / max(total[1], 1e-12) - total[2] / max(total[3], 1e-12)),
        "90%の幅（下）": float(np.percentile(gaps, 5)),
        "90%の幅（上）": float(np.percentile(gaps, 95)),
        "片側のp": float(max((gaps <= 0).mean(), 1.0 / _DRAWS)),
    }
