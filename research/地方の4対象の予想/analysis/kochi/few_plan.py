"""改善の案の買い方: 1番人気と、割安な馬3頭だけで組む。買う時刻に見えている材料だけから、印・買い目・推奨度を決める純粋な関数。どのレースでも必ず買い目を出す。

割安な順 = 2〜9番人気の中で、予想の勝つ確率 ÷ 単勝の売れ方 が大きい順（1位は、決めた方式の ◎ と必ず同じ馬）。
印: ◎=割安1位、○=1番人気、▲=割安2位、△=割安3位（単勝 20 倍以上なら ☆）。買う馬だけに付ける。消=5番人気までで買わない馬のうち、予想の勝つ確率が売れ方より低い馬。
形:
- 1頭軸: ○ から ◎▲△ へ流す。3連単は ○ を1着に固定する。
- 2頭軸: ◎ と ○ を軸に、▲△ へ流す。3連単は、◎ か ○ が1着で、もう1頭が2着か3着。
推奨度は決めた方式と同じ決め方（割安1位と1番人気がそろって来る見込み。A・B・C と、買う時刻のオッズが無いときの D）。C は金額と点数を下げる。
D は、どの案も同じ買い目（複勝 ◎▲ と3連単1点）。馬は、もっと前に発表されたオッズがあればそれで、無ければ材料から見込んだ売れ方で選ぶ。
"""

from __future__ import annotations

from dataclasses import dataclass

import few_horses
import forms
import here  # noqa: F401
import base
import decision
import numpy as np
import strategy
from race_view import RaceView
from strategy import Bet

Line = tuple[str, list[tuple[int, ...]], int]
LIVE, OLD, NOTHING = "買う時刻", "古い", "無い"
LONGSHOT = 20.0


@dataclass(frozen=True)
class Amounts:
    """1点の円（0 = 買わない）。"""

    win: int = 0                 # 単勝: ◎▲
    place: int = 0               # 複勝: ◎▲
    wide: int = 0
    quinella: int = 0
    trio: int = 0
    trifecta: int = 0
    points: int = 24             # 3連単の点数の上限（当たる確率の高い順）


#: 買う時刻のオッズが無いとき（どの案も同じ）: 複勝を中心にして、3連単は1点だけ。
NO_ODDS = Amounts(place=200, trifecta=100, points=1)
#: 選んだ形の券種がどれも売られていないときに、売っているものを 100 円ずつ買う形。
ANY = Amounts(win=100, place=100, wide=100, quinella=100, trio=100, trifecta=100, points=1)


@dataclass(frozen=True)
class Plan:
    likely: Amounts              # 推奨度 A・B
    unlikely: Amounts            # 推奨度 C
    two_axis: bool = False


def grade_of(view: RaceView, odds_from: str) -> tuple[str, float]:
    """推奨度と、◎ と1番人気を軸にした3連単が当たる見込み。決めた方式と同じ値。"""
    cheap, favorite = few_horses.cheap_order(view)[0], view.favorite
    chance = strategy.hit_chance(view, cheap, favorite, forms.partners(view, (cheap, favorite))[:6])
    return strategy.grade_of(chance, odds_from != LIVE), chance


def lines_of(view: RaceView, order: list[int], amounts: Amounts, two_axis: bool) -> list[Line]:
    """1番人気と、並べた3頭 ``order``（案では割安な順）で作る、（券種, 組の位置, 1点の円）の並び。"""
    first, favorite = order[0], view.favorite
    if two_axis:
        pairs, trios, exact = [(first, favorite)], [(first, favorite, x) for x in order[1:]], few_horses.either_first(first, favorite, order[1:])
    else:
        pairs, trios, exact = few_horses.flow(favorite, order, 2), few_horses.flow(favorite, order, 3), few_horses.first_fixed(favorite, order)
    best = [(at,) for at in order[:2]]
    found = [("単勝", best, amounts.win), ("複勝", best, amounts.place), ("ワイド", pairs, amounts.wide), ("馬連", pairs, amounts.quinella), ("3連複", trios, amounts.trio),
             ("3連単", few_horses.top_by(view, "3連単", exact, amounts.points), amounts.trifecta)]
    return [(ticket, combos, yen) for ticket, combos, yen in found if yen]


def bets_of(view: RaceView, amounts: Amounts, two_axis: bool) -> list[Bet]:
    """売っている券種だけの買い目。"""
    wanted = lines_of(view, few_horses.cheap_order(view)[:3], amounts, two_axis)
    return [bet for ticket, combos, yen in wanted if ticket in view.sold for bet in forms.bets(view, ticket, combos, yen)]


def sure_bets(view: RaceView, plan: Plan, amounts: Amounts, two_axis: bool) -> list[Bet]:
    """必ず買い目を出す: 選んだ形 → その案の小さい形 → 売っている券種を 100 円ずつ → 馬単・複勝・単勝のどれか、の順に、最初に組めたもの。"""
    for some, both in ((amounts, two_axis), (plan.unlikely, plan.two_axis), (ANY, False)):
        found = bets_of(view, some, both)
        if found:
            return found
    return strategy.spare_bets(view, view.favorite, few_horses.cheap_order(view)[0], 500)


def marks_of(view: RaceView, bets: list[Bet], odds_from: str) -> dict[int, str]:
    cheap = few_horses.cheap_order(view)[:3]
    last = "☆" if len(cheap) == 3 and view.win[cheap[2]] >= LONGSHOT else "△"
    names = {**dict(zip(cheap, ("◎", "▲", last))), view.favorite: "○"}
    used = {number for bet in bets for number in bet[1:4] if number}
    out = {at: mark for at, mark in names.items() if int(view.numbers[at]) in used or mark == "◎"}
    if odds_from != NOTHING:
        out |= {int(at): "消" for at in np.flatnonzero((view.rank <= 5) & (view.value < 1.0)) if int(at) not in names}
    return {int(view.numbers[at]): mark for at, mark in sorted(out.items())}


def reasons_of(view: RaceView, bets: list[Bet], two_axis: bool, grade: str, chance: float, odds_from: str) -> list[str]:
    best, favorite = few_horses.cheap_order(view)[0], view.favorite
    guessed = odds_from == NOTHING
    top = "売れ方の見込みで1番手" if guessed else "1番人気"          # 印の名前は書かない（通知の印は、レースの型と勝つ確率で付け直す）
    out = [f"割安な馬 {view.numbers[best]}番: {'売れ方の見込みが2〜9番手の馬' if guessed else '2〜9番人気'}の中で、勝つ確率（{view.p1[best]:.0%}）が売れ方（{view.share[best]:.0%}）に比べていちばん高い",
           f"{top} {view.numbers[favorite]}番（勝つ確率 {view.p1[favorite]:.0%}）。{f'割安な馬と{top}の2頭を軸に、割安な順の2頭へ' if two_axis else f'{top}を軸に、割安な順の3頭へ'}",
           f"割安な馬と1番人気がそろって3着以内に来て、相手6頭への3連単が当たる見込みは {chance:.0%}（推奨度の元）"]
    if guessed:
        return [out[0], "オッズが届いていないため、材料から見込んだ売れ方で馬を選んだ代替の買い目（複勝を中心に、3連単は1点だけ）"]
    if odds_from == OLD:
        return [out[0], "買う時刻のオッズが届いていないため、もっと前に発表されたオッズで馬を選んだ代替の買い目（複勝を中心に、3連単は1点だけ）"]
    if grade == "C":
        out.append("◎ と1番人気がそろって来る見込みが低いので、点数と金額を下げた")
    value = strategy.expected_return(view, bets)
    return [*out, f"期待値は低い（回収率の見込み {value:.0%}）。必ず買い目を出すレースなので、出している"] if round(value, 2) < 1.0 else out


def decide(view: RaceView, plan: Plan, odds_from: str = LIVE) -> decision.Decision:
    """1レースの判断。``odds_from`` は、オッズが 買う時刻・古い・無い のどれか。"""
    grade, chance = grade_of(view, odds_from)
    amounts = NO_ODDS if odds_from != LIVE else plan.likely if grade in "AB" else plan.unlikely
    two_axis = plan.two_axis and odds_from == LIVE
    bets = sure_bets(view, plan, amounts, two_axis)
    kind = decision.NORMAL if odds_from == LIVE else decision.FALLBACK
    return decision.Decision(view.race_id, base.KOCHI_FINAL, marks_of(view, bets, odds_from), bets, kind, grade, reasons_of(view, bets, two_axis, grade, chance, odds_from))
