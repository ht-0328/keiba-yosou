"""もし「割安な馬と1番人気がそろって来やすい」のが本物なら、買い方の見込みの回収率はいくつになるかを数える部品。

「そろう」= 2頭がどちらも3着以内で、どちらかが1着（決めた方式の3連単が当たるための条件。k29_pairing.py と同じ）。
締め切りの予想の着順の確率のうち、1番人気と割安 n 位の馬がそろう着順を、もう見た期間で見込みより多かった倍率だけ増やし、残りの着順を縮めて、合計を 1 に戻す。
確定オッズを使うので、見込みを数えるためだけに使う（買い目の入力にしない）。
"""

from __future__ import annotations

from collections.abc import Sequence

import few_horses
import here  # noqa: F401
import informed
import numpy as np
import year_swing
from cases import Case
from tally import Form

PLACES = 3                   # 割安な順の、何位までの馬との組を見るか


def spots(case: Case, horse: int) -> np.ndarray:
    """``horse`` と1番人気がそろう着順の印（1着 i・2着 j・3着 k）。"""
    favorite = case.view.favorite
    mask = np.zeros((len(case.view.numbers),) * 3, dtype=bool)
    mask[horse, favorite], mask[favorite, horse], mask[horse, :, favorite], mask[favorite, :, horse] = True, True, True, True
    return mask


def ratio(table: Sequence[Case], place: int) -> float:
    """1番人気と割安 ``place`` 位（1〜）がそろった回数 ÷ 締め切りの予想の見込みの回数。"""
    hits = hope = 0.0
    for case in table:
        cheap = few_horses.cheap_order(case.view)
        if case.finish is None or len(cheap) < place:
            continue
        mask = spots(case, cheap[place - 1])
        hits += mask[tuple(case.finish)]
        hope += informed.order_of(case.view)[mask].sum()
    return hits / hope


def ratios(table: Sequence[Case]) -> tuple[float, ...]:
    return tuple(ratio(table, place) for place in range(1, PLACES + 1))


def lifted(order: np.ndarray, masks: Sequence[np.ndarray], times: Sequence[float]) -> np.ndarray:
    """印の着順を、それぞれの倍率だけ増やした着順の確率（合計 1）。2つの印に入る着順は、先の印の倍率を使う。"""
    order, scale = order / order.sum(), np.ones(order.shape)
    for mask, time in reversed(list(zip(masks, times))):
        scale[mask] = time
    raised = np.any(masks, axis=0) if len(masks) else np.zeros(order.shape, dtype=bool)
    left = 1.0 - (order * scale)[raised].sum()
    return np.where(raised, order * scale, order * left / order[~raised].sum())


def expected(table: Sequence[Case], form: Form, times: Sequence[float]) -> float:
    """割安 1位・2位…と1番人気がそろう確率を ``times`` 倍にした世界での、見込みの回収率。空なら、締め切りの予想のまま。"""
    back = cost = 0.0
    for case in table:
        lines = form(case)
        stake = sum(len(combos) * yen for _, combos, yen in lines)
        if not stake:
            continue
        masks = [spots(case, horse) for horse in few_horses.cheap_order(case.view)[:len(times)]]
        back += (lifted(informed.blended(case), masks, times) * year_swing.payoff(case, lines)).sum()
        cost += stake
    return back / cost
