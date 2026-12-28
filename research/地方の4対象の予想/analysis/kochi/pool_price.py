"""買う時刻の単勝オッズから、締め切り後の各券種のオッズを見積もる（3連単などは、買う時刻のオッズが過去に残っていないため）。

- 券種ごとに「1着の馬の売れ方 ∝ 単勝の確率の a1 乗、2着 ∝ a2 乗、3着 ∝ a3 乗」と見て、その券種の確定オッズの割合にいちばん合う a を探す。
- 高知ファイナルの3連単は、オッズから見た払戻率がどの年も 77%（ほかの券種は 72.5〜80%）。見積もりのオッズ = 払戻率 ÷ その組の売れ方の割合。
- 見積もりは、その年より前のファイナルだけで決める。
"""

from __future__ import annotations

import here  # noqa: F401
import base
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import stage_model

RATE = {"単勝": 0.80, "複勝": 0.80, "枠連": 0.75, "馬連": 0.75, "馬単": 0.75, "ワイド": 0.75, "3連複": 0.725, "3連単": 0.77}
START = np.array([1.0, 0.9, 0.8])


def order_share(win: np.ndarray, power: np.ndarray) -> np.ndarray:
    """単勝の確率 → （1着・2着・3着）の売れ方の表。"""
    logs = np.log(win)
    return stage_model.order_from_scores(power[0] * logs, power[1] * logs, power[2] * logs)


def collapse(order: np.ndarray, ticket: str) -> np.ndarray:
    """順番の表を、券種ごとの組の割合の表（馬の位置で引く）にする。順番を問わない券種は、どの順で引いても同じ値。"""
    if ticket == "3連単":
        return order
    if ticket == "3連複":
        return sum(np.transpose(order, axes) for axes in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
    if ticket == "馬単":
        return order.sum(axis=2)
    if ticket == "馬連":
        pair = order.sum(axis=2)
        return pair + pair.T
    if ticket == "ワイド":
        return collapse(order, "3連複").sum(axis=2)
    exacta = order.sum(axis=2)
    first = exacta.sum(axis=1)
    return first if ticket == "単勝" else first + exacta.sum(axis=0) + order.sum(axis=(0, 1))


def fit(races: list[tuple[np.ndarray, np.ndarray]], ticket: str) -> np.ndarray:
    """``races`` は（単勝の確率, その券種の確定の売れ方の割合の表）の並び。食い違い（交差エントロピー）がいちばん小さい a を返す。"""
    def loss(power: np.ndarray) -> float:
        total = 0.0
        for win, share in races:
            table = collapse(order_share(win, power), ticket)
            total -= float((share * np.log(np.clip(table, 1e-12, None) / table.sum())).sum())
        return total / len(races)

    return minimize(loss, START, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-5, "maxiter": 150}).x


def final_share(numbers: np.ndarray, part: pd.DataFrame, ticket: str) -> np.ndarray:
    """1レースの確定オッズの表（a・b・c・odds）→ 馬の位置で引く割合の表（合計 1）。順番を問わない券種は、全部の並びに同じ値を入れてから合計を 1 にする。"""
    size = base.SIZE[ticket]
    at = {int(number): index for index, number in enumerate(numbers)}
    table = np.zeros((len(numbers),) * size)
    for a, b, c, odds in part[["a", "b", "c", "odds"]].itertuples(index=False):
        spots = [at.get(int(number)) for number in (a, b, c)[:size]]
        if None in spots:
            continue
        orders = [spots] if ticket not in base.UNORDERED else [spots, spots[::-1]] if size == 2 else [[spots[i] for i in axes] for axes in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))]
        for order in orders:
            table[tuple(order)] = 1.0 / odds
    return table / table.sum()
