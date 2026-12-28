"""改善案の土台: 1番人気と、割安な馬3頭だけで組む買い目の部品（買う時刻に見えている材料だけを使う）。

割安さ = 予想の勝つ確率 ÷ 単勝の売れ方。探すのは2〜9番人気（決めた方式の ◎ の決め方と同じなので、◎ は必ず同じ馬になる）。
- ◎ = 割安1位、○ = 1番人気、▲ = 割安2位、△ = 割安3位。
"""

from __future__ import annotations

from itertools import combinations, permutations

import here  # noqa: F401
import numpy as np
from race_view import RaceView

LOW, HIGH = 2, 9
Combo = tuple[int, ...]


def cheap_order(view: RaceView, low: int = LOW, high: int = HIGH) -> list[int]:
    """人気の帯の中の馬を、割安な順に並べる（馬の位置）。"""
    band = (view.rank >= low) & (view.rank <= high)
    order = np.argsort(-np.where(band, view.value, -1.0), kind="stable")
    return [int(at) for at in order if band[at]]


def flow(axis: int, others: list[int], size: int) -> list[Combo]:
    """1頭軸の流し（順番を問わない券種）。"""
    return [(axis, *some) for some in combinations(others, size - 1)]


def first_fixed(axis: int, others: list[int]) -> list[Combo]:
    """軸を1着に固定した3連単。"""
    return [(axis, *some) for some in permutations(others, 2)]


def either_first(one: int, other: int, others: list[int]) -> list[Combo]:
    """軸2頭のどちらかが1着で、もう1頭が2着か3着の3連単（決めた方式と同じ並び）。"""
    return [combo for x in others for combo in ((other, one, x), (other, x, one), (one, other, x), (one, x, other))]


def frame_pairs(view: RaceView, pairs: list[Combo]) -> list[Combo]:
    """馬の組を枠の組（枠番 − 1）に直す。同じ枠の組は、その枠に2頭以上いるときだけ。重なった組は1つにする。"""
    count = np.bincount(view.frames, minlength=10)
    made = [tuple(sorted((int(view.frames[a]), int(view.frames[b])))) for a, b in pairs]
    return [(a - 1, b - 1) for a, b in dict.fromkeys(made) if a != b or count[a] >= 2]


def top_by(view: RaceView, ticket: str, combos: list[Combo], count: int, by: str = "確率") -> list[Combo]:
    """組を、当たる確率か期待値（確率 × 見積もりのオッズ）の高い順に ``count`` 点まで絞る。"""
    chance, price = view.chance(ticket), view.price(ticket)
    score = [chance[combo] * (price[combo] if by == "期待値" else 1.0) for combo in combos]
    return [combos[at] for at in np.argsort(-np.array(score), kind="stable")[:count]]
