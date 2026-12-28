"""運を除いた見積もり: 買った組が「平均すればどれだけ戻るはずだったか」を、確定の市場と予想を混ぜた当たる確率で出す部品（評価だけに使う。判断には使わない）。

- 回収率は、高い払戻が1つ当たるかどうかで大きく動く。当たり外れの代わりに当たる確率を使えば、同じレースの数でも揺れがずっと小さくなる。
- 混ぜた確率 = 確定オッズから読む市場の確率・自分の予想・買う時刻の払戻の見込みから読む確率の3つを、logit の足し算で混ぜたもの。
- 重みは券種ごとに、数える期間を除いた残りの2期間の当たりだけで決める（自分の期間の当たりを見ない）。
- 確定オッズは買う時刻には分からないので、この値で買う組を選んではいけない。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RIDGE = 1.0          # 重みの大きさに掛ける罰（数万行に対する 1 なので、ほとんど効かない）
STEPS = 30


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def material(rows: pd.DataFrame) -> np.ndarray:
    """定数・確定の市場・自分の予想・買う時刻の払戻の見込み。"""
    return np.column_stack([np.ones(len(rows)), logit(rows["q"].to_numpy(float)), logit(rows["p"].to_numpy(float)), logit(0.75 / rows["pay"].to_numpy(float))])


def fit(x: np.ndarray, won: np.ndarray) -> np.ndarray:
    """当たり外れに合う重み（logistic 回帰。ニュートン法）。"""
    weights = np.zeros(x.shape[1])
    for _ in range(STEPS):
        p = 1 / (1 + np.exp(-(x @ weights)))
        slope = x.T @ (p - won) + RIDGE * weights
        curve = (x * (p * (1 - p))[:, None]).T @ x + RIDGE * np.eye(x.shape[1])
        move = np.linalg.solve(curve, slope)
        weights = weights - move
        if np.abs(move).max() < 1e-8:
            break
    return weights


def mixed(table: pd.DataFrame) -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray]]:
    """混ぜた当たる確率と、(券種, 期間) ごとの重み。``table`` は q・p・pay・won・period・ticket を持つ（確定オッズの無い組は NaN のまま）。"""
    out, weights = np.full(len(table), np.nan), {}
    good = np.isfinite(table[["q", "p", "pay"]]).all(axis=1).to_numpy()
    kind, period = table["ticket"].to_numpy(), table["period"].to_numpy()
    for ticket in np.unique(kind):
        for name in np.unique(period):
            learn, use = good & (kind == ticket) & (period != name), good & (kind == ticket) & (period == name)
            weight = fit(material(table[learn]), table.loc[learn, "won"].to_numpy(float))
            out[use] = 1 / (1 + np.exp(-(material(table[use]) @ weight)))
            weights[(ticket, name)] = weight
    return out, weights
