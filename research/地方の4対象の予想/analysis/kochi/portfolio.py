"""期待値の高い組に、当たりやすさに合わせて金額を配る買い方（3連単を中心に、ほかの券種も同じ物差しで並べる）。

- 候補: 当たる確率が ``floor`` 以上の組のうち、期待値（確率 × 締め切り後のオッズの見積もり）が高い順に ``count`` 点。
- 金額: 予算を 100 円の単位で、確率に比例して配る（当たりやすい組ほど厚く、どの組が当たっても戻りが大きく違わないようにする）。
- 期待値の線を満たす組が無くても、いちばん高い組から必ず ``count`` 点を出す（見送らない）。
"""

from __future__ import annotations

import numpy as np

import forms
from race_view import RaceView

Pick = tuple[str, tuple[int, ...], float, float]          # 券種・馬の位置の組・確率・期待値


def candidates(view: RaceView, ticket: str, count: int, floor: float, mask: np.ndarray | None = None) -> list[Pick]:
    chance, price = view.chance(ticket), view.price(ticket)
    return [(ticket, combo, float(chance[combo]), float(chance[combo] * price[combo])) for combo in forms.best(view, ticket, count, "期待値", mask, floor)]


def split(weights: np.ndarray, units: int) -> np.ndarray:
    """``units`` 個の 100 円を、重みに比例して配る（端数は、足りない分の大きい順）。"""
    ideal = weights / weights.sum() * units
    given = np.floor(ideal).astype(int)
    for at in np.argsort(-(ideal - given), kind="stable")[:units - int(given.sum())]:
        given[at] += 1
    return given


def stake(view: RaceView, picks: list[Pick], budget: int, how: str = "確率") -> list[tuple[str, int, int, int, int]]:
    """買い目に金額を付ける。``how`` は "確率"（確率に比例）か "平ら"（同じ金額）。配分が 0 の組は買わない。"""
    if not picks:
        return []
    weights = np.array([pick[2] for pick in picks]) if how == "確率" else np.ones(len(picks))
    units = split(weights, budget // 100)
    return [bet for pick, unit in zip(picks, units) if unit > 0 for bet in forms.bets(view, pick[0], [pick[1]], int(unit) * 100)]
