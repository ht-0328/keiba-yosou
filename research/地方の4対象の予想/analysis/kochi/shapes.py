"""改善研究で比べる買い方の形を組む部品。形は ``Case -> [（券種, 組の並び, 1点の円）]``（tally.py で数える）。

馬の選び方（並べ方）と、券種ごとの組み方を分けて持つ。同じ組み方で並べ方だけを替えられるので、「人気順で同じことをしたら」を必ず並べられる。
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations, permutations

import few_horses
import forms
import here  # noqa: F401
import numpy as np
from base import SIZE
from cases import Case, frame_chance
from race_view import RaceView
from tally import Form, Line

Order = Callable[[RaceView], list[int]]


def in_band(view: RaceView, score: np.ndarray, low: int, high: int) -> list[int]:
    band = (view.rank >= low) & (view.rank <= high)
    return [int(at) for at in np.argsort(-np.where(band, score, -np.inf), kind="stable") if band[at]]


def both_cheap(view: RaceView) -> np.ndarray:
    """勝つ確率と3着以内の確率の、割安さの平均（掛けて平方根）。"""
    return np.sqrt(view.value * view.top3 / forms.pool_price_top3(view))


#: 馬の並べ方。どれも買う時刻に見えている材料だけを使う。
ORDERS: dict[str, Order] = {
    "割安順": few_horses.cheap_order,
    "割安順（2〜12番人気）": lambda view: few_horses.cheap_order(view, 2, 12),
    "割安順（3〜9番人気）": lambda view: few_horses.cheap_order(view, 3, 9),
    "割安順（1〜18番人気）": lambda view: few_horses.cheap_order(view, 1, 18),
    "勝ちと3着内の割安順": lambda view: in_band(view, both_cheap(view), 2, 9),
    "勝つ確率の差の順": lambda view: in_band(view, view.p1 - view.share, 2, 9),
    "3着内率×複勝の下限の順": lambda view: in_band(view, view.top3 * np.nan_to_num(view.place_low), 2, 9),
    "来そうな順": lambda view: [int(at) for at in np.argsort(-(view.p2 + view.p3), kind="stable")],
    "人気順": lambda view: [int(at) for at in np.argsort(view.rank, kind="stable")],
    "割高な順": lambda view: in_band(view, -view.value, 2, 9),
}
AXES: dict[str, Callable[[RaceView], int]] = {"1番人気": lambda view: view.favorite, "割安1位": lambda view: few_horses.cheap_order(view)[0], "2番人気": lambda view: int(np.flatnonzero(view.rank == 2)[0]), "予想1位": lambda view: int(np.argmax(view.p1))}


def picked(order: str, view: RaceView, count: int, without: tuple[int, ...] = ()) -> list[int]:
    return [at for at in ORDERS[order](view) if at not in without][:count]


def pairs_of(ticket: str, view: RaceView, pairs: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    return few_horses.frame_pairs(view, pairs) if ticket == "枠連" else pairs


def flow(ticket: str, axis: int, others: list[int], view: RaceView) -> list[tuple[int, ...]]:
    """1頭軸の組。券種の名前は、3連単だけ「軸1着」と「マルチ」に分ける。"""
    if ticket == "3連単・軸1着":
        return few_horses.first_fixed(axis, others)
    if ticket == "3連単・マルチ":
        return [combo for a, b in combinations(others, 2) for combo in permutations((axis, a, b))]
    if ticket == "3連複":
        return few_horses.flow(axis, others, 3)
    return pairs_of(ticket, view, [(axis, other) for other in others])


def axis_form(ticket: str, axis: str, order: str, count: int, yen: int = 100) -> Form:
    """1頭軸の流し。相手は、並べ方の上から（軸を除いて）``count`` 頭。"""
    def form(case: Case) -> list[Line]:
        head = AXES[axis](case.view)
        return [(ticket.split("・")[0], flow(ticket, head, picked(order, case.view, count, (head,)), case.view), yen)]
    return form


def box_form(ticket: str, order: str, count: int, favorite: bool, yen: int = 100) -> Form:
    """並べ方の上から ``count`` 頭（``favorite`` なら1番人気も足す）の箱。"""
    size = {"3連複": 3, "3連単": 3}.get(ticket, 2)

    def form(case: Case) -> list[Line]:
        view = case.view
        group = picked(order, view, count, (view.favorite,) if favorite else ()) + ([view.favorite] if favorite else [])
        combos = list(permutations(group, size)) if ticket in ("3連単", "馬単") else list(combinations(group, size))
        return [(ticket, pairs_of(ticket, view, combos), yen)]
    return form


def single_form(ticket: str, order: str, count: int, yen: int = 100) -> Form:
    return lambda case: [(ticket, [(at,) for at in picked(order, case.view, count)], yen)]


def two(view: RaceView) -> tuple[int, int]:
    """決めた方式の軸2頭（割安1位・1番人気）。"""
    return few_horses.cheap_order(view)[0], view.favorite


def two_form(ticket: str, order: str, count: int, yen: int = 100) -> Form:
    """軸2頭の流し。3連単は、軸のどちらかが1着・もう1頭が2着か3着。"""
    def form(case: Case) -> list[Line]:
        one, other = two(case.view)
        others = picked(order, case.view, count, (one, other))
        return [(ticket, few_horses.either_first(one, other, others) if ticket == "3連単" else [(one, other, x) for x in others], yen)]
    return form


def pair_form(ticket: str, yen: int = 100, back: bool = False) -> Form:
    """軸2頭だけの組（◎−○）。"""
    return lambda case: [(ticket, pairs_of(ticket, case.view, [two(case.view)[::-1] if back else two(case.view)]), yen)]


def best_form(ticket: str, count: int, by: str, yen: int = 100, last: int = 99) -> Form:
    """全部の組（``last`` 番人気までの馬だけ）から、期待値か確率の高い順に ``count`` 点。枠連は、買う時刻の枠連のオッズを使う（人気では絞らない）。"""
    if ticket == "枠連":
        return lambda case: [("枠連", best_frames(case, count, by), yen)]
    return lambda case: [(ticket, forms.best(case.view, ticket, count, by, mask=popular_only(case.view, SIZE[ticket], last)), yen)]


def popular_only(view: RaceView, size: int, last: int) -> np.ndarray:
    """``last`` 番人気までの馬だけの組を通す表。"""
    inside = view.rank <= last
    return np.all(np.meshgrid(*[inside] * size, indexing="ij"), axis=0)


def most_sold(ticket: str, count: int, yen: int = 100) -> Form:
    """売れている組の順（見積もりのオッズの低い順）に ``count`` 点。8番人気までの馬から組む。"""
    def form(case: Case) -> list[Line]:
        price, group = case.view.price(ticket), picked("人気順", case.view, 8)
        combos = permutations(group, SIZE[ticket]) if ticket in ("3連単", "馬単") else combinations(group, SIZE[ticket])
        return [(ticket, sorted(combos, key=lambda combo: price[combo])[:count], yen)]
    return form


def best_frames(case: Case, count: int, by: str) -> list[tuple[int, ...]]:
    price = np.nan_to_num(case.bracket)
    score = np.triu(frame_chance(case.view) * (price if by == "期待値" else price > 0))
    return [tuple(int(at) for at in np.unravel_index(spot, score.shape)) for spot in np.argsort(-score, axis=None, kind="stable")[:count] if score.flat[spot] > 0]


def cut(form: Form, count: int, by: str) -> Form:
    """1つの券種の形を、期待値か確率の高い順に ``count`` 点まで絞る。"""
    def less(case: Case) -> list[Line]:
        return [(ticket, few_horses.top_by(case.view, ticket, combos, count, by), yen) for ticket, combos, yen in form(case)]
    return less


def add(*parts: Form) -> Form:
    return lambda case: [line for part in parts for line in part(case)]


def switch(when: Callable[[RaceView], bool], yes: Form, no: Form) -> Form:
    return lambda case: (yes if when(case.view) else no)(case)
