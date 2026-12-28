"""勝つ確率 → 1・2・3着の組の確率（3連単の表）→ 9券種の当たる確率。対象ごとの指数を使う。ほかの担当が読み込む部品。

    import pool_order
    order = pool_order.order(win, numbers, "南関東")             # win は馬ごとの勝つ確率（合計は 1 にそろえる）。馬 i・j・k（渡した並びの番号）が 1・2・3着の確率の表
    table = pool_order.ticket_probabilities(win, numbers, frames, "南関東", sold=..., runners=...)   # ticket・a・b・c・p

- 2着・3着は、残りの馬の「勝つ確率の何乗」の割合。馬番の近い馬どうしが続けて来やすい分も入る（ばんえいで大きい。南関東は小さい。レースの少ない高知ファイナル・交流重賞は南関東の値を借りる）。
- 渡した勝つ確率は変えない（単勝の確率は、渡したまま）。
指数の決め方と確かめは c01_order_fit.py。指数は reports/地方の4対象の予想/pools/models/order-powers.json（選ぶ期間より前だけで決めたもの）。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

import pool_paths
import base
import pool_features
import tickets

PATH = pool_paths.MODELS / "order-powers.json"


@lru_cache(maxsize=1)
def powers() -> dict[str, dict]:
    """対象 → first（市場の割合 → 勝つ確率の指数）・second・third（勝つ確率 → 2着・3着の指数）・near_second・near_third（馬番の差 1・2・3 の上乗せ。log）。"""
    return json.loads(PATH.read_text(encoding="utf-8"))


def order(win: Sequence[float], numbers: Sequence[int], target: str, power: dict | None = None) -> np.ndarray:
    at = np.asarray(numbers, dtype=int) - 1
    grid = np.zeros((1, pool_features.HORSES))
    grid[0, at] = np.clip(np.asarray(win, dtype=float), 1e-9, None)
    grid /= grid.sum()
    return pool_features.order_tables(grid, {**(power or powers()[target]), "first": 1.0}, three=True)[0][np.ix_(at, at, at)]


def ticket_probabilities(win: Sequence[float], numbers: Sequence[int], frames: Sequence[int], target: str, sold: Sequence[str] = base.TICKETS, runners: int | None = None) -> pd.DataFrame:
    """``runners`` は複勝の対象（2着までか3着までか）を決める、発売のときの頭数。取消で減ったあとに省くと、対象を間違えることがある。"""
    return tickets.probabilities(order(win, numbers, target), numbers, frames, sold, runners)
