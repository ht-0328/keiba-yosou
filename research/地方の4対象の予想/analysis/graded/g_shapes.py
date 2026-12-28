"""型に合わせた買い方。どれも Field（買う時刻に見えている馬の並び）だけから、買い目（券種, a, b, c, 円）の並びを決める。

中身は docs/交流重賞の重点改善-先に決めたこと.md の 5 のとおり。空の並びを返したレースは「決めた方式の複勝1点」で買う（どの形も、全レースで買い目を出す）。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import combinations, permutations

from g_field import Field

Bet = tuple[str, int, int, int, int]
STAKE, TYPED_STAKE = 100, 500          # 1点の金額。金額に差を付ける形では、型に当てはまるレースの2点に 500 円ずつ
FIRM = 1.5                             # 断然の1番人気の単勝
KAWASAKI = "45"


def bets(ticket: str, sets: Iterable[tuple[int, ...]], stake: int = STAKE) -> list[Bet]:
    return [(ticket, *numbers, *(0,) * (3 - len(numbers)), stake) for numbers in sets]


def unordered(ticket: str, numbers: tuple[int, ...], size: int) -> list[Bet]:
    """その馬どうしの全部の組。"""
    return bets(ticket, [tuple(sorted(some)) for some in combinations(numbers, size)])


def left_win(field: Field) -> list[Bet]:
    return bets("単勝", [field.jra_at(4)] if field.jra else [])


def left_place(field: Field) -> list[Bet]:
    return bets("複勝", [field.jra_at(4)] if field.jra else [])


def left_pair(ticket: str) -> Callable[[Field], list[Bet]]:
    def pair(field: Field) -> list[Bet]:
        other = [number for number in field.jra_at(4) if number != field.top]
        return bets(ticket, [tuple(sorted((field.top, number))) for number in other])
    return pair


def jra_box(ticket: str, count: int, size: int) -> Callable[[Field], list[Bet]]:
    return lambda field: unordered(ticket, field.jra[:count], size)


def top_exacta(field: Field) -> list[Bet]:
    return bets("馬単", [(field.top, other) for other in field.partners(3)])


def top_second(field: Field) -> list[Bet]:
    return bets("馬単", [(other, field.top) for other in field.partners(3)])


def top_trifecta(field: Field) -> list[Bet]:
    return bets("3連単", [(field.top, *two) for two in permutations(field.partners(3), 2)])


def top_with_local(field: Field) -> list[Bet]:
    """◎ → 中2・中3 → 中2・中3・中4・地1。"""
    thirds = field.partners(3) + field.best_local()
    return bets("3連単", [(field.top, second, third) for second in field.partners(2) for third in thirds if third != second])


def by_distance(field: Field) -> list[Bet]:
    """距離の型: 1801〜2000 m は中央だけの3連単、2001 m 以上は地方を2着の馬単、川崎は地方を入れた3連複。"""
    local = field.best_local()
    if 1801 <= field.distance <= 2000:
        return top_trifecta(field)
    if field.distance > 2000:
        return bets("馬単", [(first, second) for first in (field.top, *field.partners(1)) for second in local])
    if field.venue == KAWASAKI:
        return bets("3連複", [tuple(sorted((field.top, other, third))) for other in field.partners(2) for third in local])
    return []


def rough(line: float, stake: int = STAKE) -> Callable[[Field], list[Bet]]:
    """荒れやすさの型: 4番人気以下が勝つ見込みが線以上のレースで、4・5番人気の単勝。"""
    return lambda field: bets("単勝", [(number,) for number in field.ranked[3:5]], stake) if field.outsiders >= line else []


def rough_left(line: float, stake: int = STAKE) -> Callable[[Field], list[Bet]]:
    """荒れやすさの型・売れ残り: 同じ線以上のレースで、中央の馬の3・4番目の単勝。"""
    return lambda field: bets("単勝", [(number,) for number in field.jra[2:4]], stake) if field.outsiders >= line else []


def firm(field: Field) -> list[Bet]:
    """断然の型: 1番人気が 1.5 倍以下なら 馬単 ◎→中2・中3、それより上なら売れ残りの単勝。"""
    return bets("馬単", [(field.top, other) for other in field.partners(2)]) if field.favorite <= FIRM else left_win(field)


def shapes(line: float) -> dict[str, Callable[[Field], list[Bet]]]:
    """名前 → 買い方（文書の表の順）。``line`` は「荒れやすい」の下限（notice-roughness.json）。"""
    return {
        "売れ残りの単勝": left_win, "売れ残りの複勝": left_place, "◎と売れ残りのワイド": left_pair("ワイド"), "◎と売れ残りの馬連": left_pair("馬連"),
        "中央3頭の馬連": jra_box("馬連", 3, 2), "中央4頭の馬連": jra_box("馬連", 4, 2), "中央3頭の3連複": jra_box("3連複", 3, 3), "中央4頭の3連複": jra_box("3連複", 4, 3),
        "◎頭の馬単": top_exacta, "◎を2着の馬単": top_second, "◎頭の3連単": top_trifecta, "◎頭・3着に地方": top_with_local, "距離の型": by_distance,
        "荒れやすさの型": rough(line), "荒れやすさの型・売れ残り": rough_left(line), "断然の型": firm,
        "荒れやすさの型（1,000円と100円）": rough(line, TYPED_STAKE), "荒れやすさの型・売れ残り（1,000円と100円）": rough_left(line, TYPED_STAKE),
    }
