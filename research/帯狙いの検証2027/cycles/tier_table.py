"""レースを点数の高い順に絞った段（全部・上位 50%・20%…）ごとに、値を並べる。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .day_bootstrap import day_mean_interval

#: 絞りの段（点数の高いほうから、この割合のレースだけを残す）。
TIERS = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)


def tier_masks(score: np.ndarray, years: np.ndarray) -> dict[float, np.ndarray]:
    """段ごとの、残すレースの印。線は年ごとに決めない（全部のレースを通して点数の高い順）。ただし線を引くのに使うのは点数だけ。"""
    order = np.argsort(-score, kind="stable")
    masks = {}
    for share in TIERS:
        kept = np.zeros(len(score), dtype=bool)
        kept[order[:max(int(round(len(score) * share)), 1)]] = True
        masks[share] = kept
    return masks


def tier_rows(races: pd.DataFrame, score: np.ndarray, expected: str, actual: str) -> list[dict[str, object]]:
    """段ごとの、レースの数・1年あたりの数・見込みの平均・実際の平均（開催日を単位に引き直した幅と片側の p 値）・実際 ÷ 見込み。"""
    span = max((races["date"].max() - races["date"].min()).days / 365.25, 1e-9)
    rows = []
    for share, kept in tier_masks(score, races["year"].to_numpy()).items():
        part = races[kept]
        interval = day_mean_interval(part[actual].to_numpy(), part["date"].to_numpy())
        mean_expected = float(part[expected].mean())
        rows.append({"残す割合": share, "レース": len(part), "1年あたり": round(len(part) / span, 1), "見込みの平均": round(mean_expected, 5),
                     "実際の平均": round(interval["平均"], 5), "90%の幅（下）": round(interval["90%の幅（下）"], 5), "90%の幅（上）": round(interval["90%の幅（上）"], 5),
                     "片側のp": round(interval["片側のp"], 4), "実際 ÷ 見込み": round(interval["平均"] / max(mean_expected, 1e-12), 2)})
    return rows
