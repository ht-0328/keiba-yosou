"""改善研究で比べる「1レースの買い方」（券種の組み合わせと金額の配り方）。どれも全レースで買い目を出す。

名前の付け方: ワ=ワイド、連=馬連、複=3連複、単=3連単、数字は1点の円。「3頭」は、1番人気を軸に、割安な順の3頭へ流すこと。
"""

from __future__ import annotations

import few_horses
import forms
import here  # noqa: F401
import shapes
import strategy
from race_view import RaceView
from tally import Form

AXIS, CHEAP = "1番人気", "割安1位"


def pair_chance(view: RaceView) -> float:
    """軸2頭（割安1位と1番人気）の3連単24点が当たる見込み。決めた方式の推奨度の元と同じ値。"""
    cheap, favorite = shapes.two(view)
    return strategy.hit_chance(view, cheap, favorite, forms.partners(view, (cheap, favorite))[:6])


def unlikely(view: RaceView) -> bool:
    """推奨度 C のレース（軸2頭がそろう見込みが低い）。"""
    return pair_chance(view) < strategy.GRADE_EDGES[0]


def wide(yen: int, axis: str = AXIS) -> Form:
    return shapes.axis_form("ワイド", axis, "割安順", 3, yen)


def quinella(yen: int, axis: str = AXIS) -> Form:
    return shapes.axis_form("馬連", axis, "割安順", 3, yen)


def bracket(yen: int) -> Form:
    return shapes.axis_form("枠連", AXIS, "割安順", 3, yen)


def trio(yen: int, axis: str = AXIS) -> Form:
    return shapes.axis_form("3連複", axis, "割安順", 3, yen)


def first(yen: int, axis: str = AXIS, points: int = 6) -> Form:
    form = shapes.axis_form("3連単・軸1着", axis, "割安順", 3, yen)
    return form if points >= 6 else shapes.cut(form, points, "確率")


def outside(form_of) -> Form:
    """割安1位を軸に、割安2〜4位へ（1番人気は入れない）。"""
    def form(case):
        order = few_horses.cheap_order(case.view)
        return form_of(case.view, order[0], order[1:4])
    return form


def no_favorite(wide_yen: int, quinella_yen: int, trio_yen: int, first_yen: int, points: int) -> Form:
    """1番人気を買わない形: 割安1位を軸に、割安2〜4位へのワイド・馬連・3連複・3連単（軸1着）。"""
    def make(view: RaceView, axis: int, others: list[int]):
        exact = few_horses.top_by(view, "3連単", few_horses.first_fixed(axis, others), points)
        return [("ワイド", few_horses.flow(axis, others, 2), wide_yen), ("馬連", few_horses.flow(axis, others, 2), quinella_yen), ("3連複", few_horses.flow(axis, others, 3), trio_yen), ("3連単", exact, first_yen)]
    return outside(make)


def win(count: int, yen: int) -> Form:
    return shapes.single_form("単勝", "割安順", count, yen)


def place(count: int, yen: int) -> Form:
    return shapes.single_form("複勝", "割安順", count, yen)


def decided() -> Form:
    """決めた方式（推奨度 A・B は24点＋ワイド・馬連 300 円、C は6点＋200 円）。"""
    all24 = shapes.two_form("3連単", "来そうな順", 6)
    likely = shapes.add(all24, shapes.pair_form("ワイド", 300), shapes.pair_form("馬連", 300))
    less = shapes.add(shapes.cut(all24, 6, "期待値"), shapes.pair_form("ワイド", 200), shapes.pair_form("馬連", 200))
    return shapes.switch(unlikely, less, likely)


def pair8(yen: int) -> Form:
    return shapes.two_form("3連単", "割安順", 2, yen)


def pair_trio(yen: int, count: int = 6) -> Form:
    return shapes.two_form("3連複", "来そうな順", count, yen)


def pairs(wide_yen: int, quinella_yen: int) -> Form:
    return shapes.add(shapes.pair_form("ワイド", wide_yen), shapes.pair_form("馬連", quinella_yen))


def pair_less(trio_yen: int) -> Form:
    """軸2頭の形を、推奨度 C のときに小さくしたもの（3連単は確率の高い順に4点）。"""
    return shapes.add(shapes.cut(pair8(100), 4, "確率"), shapes.two_form("3連複", "割安順", 2, trio_yen), pairs(300, 100))


MAIN = shapes.add(wide(200), quinella(100), trio(200), first(100))
HALF = shapes.add(wide(100), quinella(100), trio(100), first(100, points=2))
ALL24 = shapes.two_form("3連単", "来そうな順", 6)
PAIR_TRIO = shapes.add(pair8(100), shapes.two_form("3連複", "割安順", 2, 200), pairs(600, 300))

PLANS: dict[str, Form] = {
    "決めた方式": decided(),
    "決めた方式を一律3,000円で": shapes.add(ALL24, pairs(300, 300)),
    # 1番人気を軸に、割安な順の3頭
    "3頭 ワ200複300単1着6点": shapes.add(wide(200), trio(300), first(100)),
    "3頭 ワ200連100複200単1着6点": MAIN,
    "3頭 ワ300連100複200単1着6点": shapes.add(wide(300), quinella(100), trio(200), first(100)),
    "3頭 ワ300連200複200単1着6点": shapes.add(wide(300), quinella(200), trio(200), first(100)),
    "3頭 ワ300枠200複200単1着6点": shapes.add(wide(300), bracket(200), trio(200), first(100)),
    "3頭 複400単1着6点": shapes.add(trio(400), first(100)),
    "3頭 複400単マルチ18点": shapes.add(trio(400), shapes.axis_form("3連単・マルチ", AXIS, "割安順", 3)),
    "3頭 ワ200連100複200単1着6点・Cは半分": shapes.switch(unlikely, HALF, MAIN),
    # C だけ軸を替える（1番人気を買わない）
    "3頭・Cは割安1位軸（ワ100連100複100単2点）": shapes.switch(unlikely, no_favorite(100, 100, 100, 100, 2), MAIN),
    "3頭・Cは割安1位軸（ワ100複100単6点）": shapes.switch(unlikely, no_favorite(100, 0, 100, 100, 6), MAIN),
    "3頭・Cは単勝割安2頭200＋割安1位軸（ワ100単6点）": shapes.switch(unlikely, shapes.add(win(2, 200), no_favorite(100, 0, 0, 100, 6)), MAIN),
    # いつも1番人気を買わない
    "割安1位軸・1番人気なし（ワ200連100複200単6点）": no_favorite(200, 100, 200, 100, 6),
    "割安1位軸・1番人気なし（ワ100連100複100単2点）": no_favorite(100, 100, 100, 100, 2),
    # 単勝・複勝を足す
    "単300複勝300ワ200複100単2点": shapes.add(win(2, 300), place(2, 300), wide(200), trio(100), first(100, points=2)),
    "単300ワ200連100複100単2点": shapes.add(win(2, 300), wide(200), quinella(100), trio(100), first(100, points=2)),
    "単300ワ200連100複100単1着6点": shapes.add(win(2, 300), wide(200), quinella(100), trio(100), first(100)),
    "単400複勝200ワ200複100単2点": shapes.add(win(2, 400), place(2, 200), wide(200), trio(100), first(100, points=2)),
    "単300複勝300ワ200連100複100単2点": shapes.add(win(2, 300), place(2, 300), wide(200), quinella(100), trio(100), first(100, points=2)),
    "ワ300複勝300単200単1着6点": shapes.add(wide(300), place(2, 300), win(2, 200), first(100)),
    "ワ300複勝300複100単1着6点": shapes.add(wide(300), place(2, 300), trio(100), first(100)),
    "ワ300連100複勝300複100単1着6点": shapes.add(wide(300), quinella(100), place(2, 300), trio(100), first(100)),
    "単300ワ300複200単1着6点": shapes.add(win(2, 300), wide(300), trio(200), first(100)),
    "単300ワ300複200単1着6点・Cは単勝のほかを減らす": shapes.switch(unlikely, shapes.add(win(2, 300), wide(100), trio(100), first(100, points=2)), shapes.add(win(2, 300), wide(300), trio(200), first(100))),
    "単300ワ200連100複100単2点・Cは単勝のほかを減らす": shapes.switch(unlikely, shapes.add(win(2, 300), wide(100), trio(100), first(100, points=2)), shapes.add(win(2, 300), wide(200), quinella(100), trio(100), first(100, points=2))),
    # 決めた方式の軸2頭のまま、配り方だけを替える
    "軸2頭 単8点複100ワ600連300": shapes.add(pair8(100), pair_trio(100), pairs(600, 300)),
    "軸2頭 単8点ワ600連300": shapes.add(pair8(100), pairs(600, 300)),
    "軸2頭 単8点複（割安2頭）200ワ600連300": PAIR_TRIO,
    "軸2頭 単8点複（割安2頭）200ワ600連300・Cは半分": shapes.switch(unlikely, pair_less(100), PAIR_TRIO),
    "軸2頭 単8点ワ600連300・Cは半分": shapes.switch(unlikely, pair_less(0), shapes.add(pair8(100), pairs(600, 300))),
    "軸2頭 単8点複（割安2頭）200ワ300連300": shapes.add(pair8(100), shapes.two_form("3連複", "割安順", 2, 200), pairs(300, 300)),
    "軸2頭 単12点（期待値）複100ワ600連300": shapes.add(shapes.cut(ALL24, 12, "期待値"), pair_trio(100), pairs(600, 300)),
    "軸2頭 単12点（確率）複100ワ600連300": shapes.add(shapes.cut(ALL24, 12, "確率"), pair_trio(100), pairs(600, 300)),
    "軸2頭 単12点（期待値）ワ1000連500": shapes.add(shapes.cut(ALL24, 12, "期待値"), pairs(1000, 500)),
    "軸2頭 単6点（期待値）複200ワ800連400": shapes.add(shapes.cut(ALL24, 6, "期待値"), pair_trio(200), pairs(800, 400)),
    "軸2頭 単24点ワ1000連500": shapes.add(ALL24, pairs(1000, 500)),
}


def by_value(last: int = 99, **counts: tuple[int, int]) -> Form:
    """軸を決めずに、全部の組から期待値の高い順に買う形。券種 → （点数, 1点の円）。"""
    return shapes.add(*[shapes.best_form(ticket, count, "期待値", yen, last) for ticket, (count, yen) in counts.items()])


#: 期待値の高い順に買う形の、券種と点数の組み合わせ。
VALUE_MIXES = {
    "ワ500×3複100×10単100×5": {"ワイド": (3, 500), "3連複": (10, 100), "3連単": (5, 100)},
    "ワ500×3複100×5単100×5": {"ワイド": (3, 500), "3連複": (5, 100), "3連単": (5, 100)},
    "ワ500×3複100×3単100×3": {"ワイド": (3, 500), "3連複": (3, 100), "3連単": (3, 100)},
    "ワ500×2複100×5単100×5": {"ワイド": (2, 500), "3連複": (5, 100), "3連単": (5, 100)},
    "ワ300×5複100×10単100×5": {"ワイド": (5, 300), "3連複": (10, 100), "3連単": (5, 100)},
    "ワ300×5複100×5単100×5": {"ワイド": (5, 300), "3連複": (5, 100), "3連単": (5, 100)},
    "ワ300×3複100×10単100×10": {"ワイド": (3, 300), "3連複": (10, 100), "3連単": (10, 100)},
    "ワ300×3複100×5単100×10": {"ワイド": (3, 300), "3連複": (5, 100), "3連単": (10, 100)},
    "ワ200×5複100×10単100×20": {"ワイド": (5, 200), "3連複": (10, 100), "3連単": (20, 100)},
    "ワ500×3単100×5": {"ワイド": (3, 500), "3連単": (5, 100)},
    "ワ300×3単100×10": {"ワイド": (3, 300), "3連単": (10, 100)},
    "ワ500×3連100×3複100×5単100×5": {"ワイド": (3, 500), "馬連": (3, 100), "3連複": (5, 100), "3連単": (5, 100)},
    "ワ500×3枠200×2複100×5単100×5": {"ワイド": (3, 500), "枠連": (2, 200), "3連複": (5, 100), "3連単": (5, 100)},
    "ワ500×3枠300×2単100×5": {"ワイド": (3, 500), "枠連": (2, 300), "3連単": (5, 100)},
}


def value_mixes() -> dict[str, Form]:
    """全部の馬から組む形と、9番人気までの馬だけで組む形。"""
    return {f"期待値順{'' if last == 99 else f'（{last}番人気まで）'} {name}": by_value(last, **counts) for last in (99, 9) for name, counts in VALUE_MIXES.items()}


def by_popularity() -> dict[str, Form]:
    """同じ組み方を、人気順だけでしたもの（比べる相手）。1番人気を軸に、2〜4番人気の3頭。"""
    def part(ticket: str, yen: int, axis: str = AXIS) -> Form:
        return shapes.axis_form(ticket, axis, "人気順", 3, yen)

    main = shapes.add(part("ワイド", 200), part("馬連", 100), part("3連複", 200), part("3連単・軸1着", 100))
    half = shapes.add(part("ワイド", 100), part("馬連", 100), part("3連複", 100), shapes.cut(part("3連単・軸1着", 100), 2, "確率"))
    singles = lambda case: [("単勝", [(at,) for at in shapes.picked("人気順", case.view, 3)[1:]], 300)]
    return {"人気順で: 3頭 ワ200連100複200単1着6点・Cは半分": shapes.switch(unlikely, half, main),
            "人気順で: 単300ワ200連100複100単2点": shapes.add(singles, part("ワイド", 200), part("馬連", 100), part("3連複", 100), shapes.cut(part("3連単・軸1着", 100), 2, "確率")),
            "人気順で: 決めた方式の形（1・2番人気を軸に、3〜8番人気へ）": market_pair()}


def market_pair() -> Form:
    """決めた方式と同じ形を、1番人気と2番人気の軸・3〜8番人気の相手で。"""
    def form(case):
        order = shapes.picked("人気順", case.view, 8)
        return [("3連単", few_horses.either_first(order[1], order[0], order[2:8]), 100), ("ワイド", [(order[0], order[1])], 300), ("馬連", [(order[0], order[1])], 300)]
    return form
