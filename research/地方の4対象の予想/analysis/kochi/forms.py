"""買い目の形（流し・ボックス・フォーメーション・軸・固定・期待値の順）を、RaceView から組む部品。返すのは馬の位置の組。"""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np

import pool_price
from race_view import RaceView

Combo = tuple[int, ...]


# ---- 軸の選び方 ------------------------------------------------------------------------------------------

def favorite(view: RaceView) -> int:
    """そのときの1番人気。"""
    return view.favorite


def strongest(view: RaceView) -> int:
    """勝つ確率がいちばん高い馬。"""
    return int(np.argmax(view.p1))


def strongest_not_favorite(view: RaceView) -> int:
    """1番人気を除いて、勝つ確率がいちばん高い馬。"""
    return int(np.argmax(np.where(view.rank == 1, -1.0, view.p1)))


def cheapest(view: RaceView, low: int = 2, high: int = 9) -> int:
    """人気の帯の中で、いちばん割安な馬（勝つ確率 ÷ 単勝の売れ方。今の本番の ◎ の決め方）。"""
    band = (view.rank >= low) & (view.rank <= high)
    return int(np.argmax(np.where(band, view.value, -1.0)))


def cheapest_middle(view: RaceView) -> int:
    """4〜8番人気の中で、いちばん割安な馬（中穴の軸）。"""
    return cheapest(view, 4, 8)


HEADS = {"1番人気": favorite, "予想1位": strongest, "予想1位(1番人気を除く)": strongest_not_favorite, "割安1位(2〜9番人気)": cheapest, "割安1位(4〜8番人気)": cheapest_middle}


# ---- 相手の並べ方 -----------------------------------------------------------------------------------------

def partners(view: RaceView, heads: Combo, drop: Combo = ()) -> list[int]:
    """軸を除いた馬を、2・3着に来る確率の高い順に並べる。"""
    order = np.argsort(-(view.p2 + view.p3), kind="stable")
    return [int(i) for i in order if i not in heads and i not in drop]


# ---- 3連単 ---------------------------------------------------------------------------------------------

def unique(combos: list[Combo]) -> list[Combo]:
    return [combo for combo in dict.fromkeys(combos) if len(set(combo)) == len(combo)]


def fixed(view: RaceView, head: int, place: int, near: int, wide: int) -> list[Combo]:
    """軸を ``place`` 着に固定し、残りの前の着順に相手 ``near`` 頭、後ろの着順に ``wide`` 頭。"""
    others = partners(view, (head,))
    pairs = [(a, b) for a in others[:near] for b in others[:wide] if a != b]
    return unique([{1: (head, a, b), 2: (a, head, b), 3: (a, b, head)}[place] for a, b in pairs])


def multi_one(view: RaceView, head: int, count: int) -> list[Combo]:
    """軸1頭マルチ。"""
    return unique([combo for a, b in combinations(partners(view, (head,))[:count], 2) for combo in permutations((head, a, b))])


def multi_two(view: RaceView, first: int, second: int, count: int) -> list[Combo]:
    """軸2頭マルチ。"""
    return unique([combo for a in partners(view, (first, second))[:count] for combo in permutations((first, second, a))])


def two_axis(view: RaceView, first: int, second: int, count: int) -> list[Combo]:
    """軸2頭（1着と、2着か3着）。"""
    return unique([combo for a in partners(view, (first, second))[:count] for combo in ((first, second, a), (first, a, second))])


def formation(view: RaceView, one: int, two: int, three: int, drop: Combo = ()) -> list[Combo]:
    """1着・2着・3着の頭数を決めたフォーメーション（1着は勝つ確率の順、2・3着は2・3着に来る確率の順）。"""
    firsts = [int(i) for i in np.argsort(-view.p1, kind="stable") if i not in drop][:one]
    others = partners(view, (), drop)
    return unique([(a, b, c) for a in firsts for b in others[:two] for c in others[:three]])


def best(view: RaceView, ticket: str, count: int, by: str, mask: np.ndarray | None = None, floor: float = 0.0, cap: float = np.inf) -> list[Combo]:
    """組を全部並べて、上から ``count`` 点。``by`` は "確率" か "期待値"。``floor`` は確率の下限、``cap`` は見積もりのオッズの上限。"""
    chance, price = view.chance(ticket), view.price(ticket)
    score = chance if by == "確率" else chance * price
    allowed = (chance > floor) & (price <= cap) & (mask if mask is not None else True)
    if ticket in ("馬連", "ワイド", "3連複"):
        grid = np.indices(chance.shape)
        for left, right in zip(grid[:-1], grid[1:]):
            allowed = allowed & (left < right)
    if ticket == "馬単":
        allowed = allowed & ~np.eye(len(chance), dtype=bool)
    order = np.argsort(-np.where(allowed, score, -1.0), axis=None, kind="stable")[:count]
    return [tuple(int(v) for v in np.unravel_index(i, chance.shape)) for i in order if allowed.flat[i]]


def firsts_mask(view: RaceView, heads: Combo) -> np.ndarray:
    """1着が ``heads`` のどれかの3連単だけを通す。"""
    mask = np.zeros((len(view.numbers),) * 3, dtype=bool)
    mask[list(heads)] = True
    return mask


# ---- 買い目の形に直す ----------------------------------------------------------------------------------------

def bets(view: RaceView, ticket: str, combos: list[Combo], yen: int = 100) -> list[tuple[str, int, int, int, int]]:
    out = []
    for combo in combos:
        numbers = [int(view.numbers[i]) for i in combo]
        if ticket in ("馬連", "ワイド", "3連複"):
            numbers = sorted(numbers)
        out.append((ticket, *numbers, *(0,) * (3 - len(numbers)), yen))
    return out


def pool_price_top3(view: RaceView) -> np.ndarray:
    """売れ方だけから見た3着以内の確率（2・3着は指数で少し平らにした市場の並び）。"""
    table = pool_price.order_share(view.share, np.array([1.0, 0.78, 0.66]))
    return table.sum(axis=(1, 2)) + table.sum(axis=(0, 2)) + table.sum(axis=(0, 1))
