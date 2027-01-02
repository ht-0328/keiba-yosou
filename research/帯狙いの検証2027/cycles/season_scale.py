"""点数の大きさの倍率 k を、その年に走り終えたレースの当たり方で、開催日ごとに直していく（格子の上のベイズの更新）。

確率 ∝ exp(市場の項 + k × 点数の項)。k = 1 が「直さない」。k の見込みは、始めは平均 1・散らばり ``spread`` の山で、
前の開催日までのレースの「当たった組に付けていた確率」を掛けて更新する。その日のレースには、前の日までの更新だけを使う。
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

#: k の格子（0 = 点数を使わない、2 = 2倍に効かせる）と、始めの山の散らばりの候補。
GRID = np.linspace(0.0, 2.0, 41)
SPREADS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


def prior_log(spread: float) -> np.ndarray:
    """格子の上の、始めの見込みの対数（合計 1。平均 1・散らばり ``spread`` の山を格子で切ったもの）。"""
    height = -0.5 * ((GRID - 1.0) / spread) ** 2
    return height - logsumexp(height)


def grid_winner_logs(base: np.ndarray, tilt: np.ndarray, winners: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """（レース, 格子）の、当たった組に付く確率の対数（当たりが複数なら平均）。``base`` は市場の項、``tilt`` は点数の項、``starts`` はレースごとの最初の行。"""
    sizes = np.diff(np.append(starts, len(base)))
    count = np.maximum(np.add.reduceat(winners.astype(np.float64), starts), 1.0)
    out = np.empty((len(starts), len(GRID)))
    for column, scale in enumerate(GRID):
        score = base + scale * tilt
        top = np.maximum.reduceat(score, starts)
        total = np.log(np.add.reduceat(np.exp(score - np.repeat(top, sizes)), starts)) + top
        out[:, column] = np.add.reduceat(np.where(winners, score, 0.0), starts) / count - total
    return out


def day_posteriors(winner_logs: np.ndarray, days: np.ndarray, spread: float) -> np.ndarray:
    """（レース, 格子）の、そのレースの日より前の開催日までで更新した k の見込みの対数。``days`` はレースの開催日（順不同でよい）。"""
    known = np.isfinite(winner_logs).all(axis=1)
    unique = np.unique(days)
    at = np.searchsorted(unique, days)
    by_day = np.zeros((len(unique), winner_logs.shape[1]))
    np.add.at(by_day, at[known], winner_logs[known])
    before = np.vstack([np.zeros(by_day.shape[1]), np.cumsum(by_day, axis=0)[:-1]])          # 前の開催日までの合計（その日の分は入れない）
    height = prior_log(spread) + before
    return (height - logsumexp(height, axis=1, keepdims=True))[at]


def likely_spread(years: list[np.ndarray]) -> float:
    """それまでの年の当たり方（年ごとの（レース, 格子））から、いちばん起こりやすい始めの散らばりを選ぶ。"""
    totals = [np.nansum(logs, axis=0) for logs in years]
    return max(SPREADS, key=lambda spread: sum(float(logsumexp(prior_log(spread) + total)) for total in totals))


def mixed_probability(base: np.ndarray, tilt: np.ndarray, posteriors: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """組ごとの確率（レースで合計 1）: 格子の k ごとの確率を、そのレースの k の見込みで混ぜる。"""
    sizes = np.diff(np.append(starts, len(base)))
    out = np.zeros(len(base))
    for column, scale in enumerate(GRID):
        weight = np.exp(posteriors[:, column])
        if weight.max() < 1e-9:
            continue
        score = base + scale * tilt
        shifted = np.exp(score - np.repeat(np.maximum.reduceat(score, starts), sizes))
        out += np.repeat(weight / np.add.reduceat(shifted, starts), sizes) * shifted
    return out
