"""高知ファイナルの買い方（どのレースでも必ず買い目を出す）。買う時刻に見えている材料だけから、印・買い目・推奨度を決める純粋な関数。

``decide(view, plan) -> Decision``。ファイルも時計も読まない。``view`` は race_view.RaceView（馬番・枠・単勝・複勝・着順の確率・売れ方の指数・発売の券種）。

形: 「割安な馬（◎）」と「1番人気（○）」の2頭を軸に、
- 3連単: 2頭のどちらかが1着、もう1頭が2着か3着、残りの1つに相手（▲△☆注）。
- 3連複: 2頭軸の流し。ワイド・馬連: ◎−○。
割安な馬 = 2〜9番人気の中で、勝つ確率 ÷ 単勝の売れ方 がいちばん大きい馬。
オッズが無い・古いときは、材料から見込んだ売れ方を入れた view を渡し、``kind=代替`` にする（形は同じ）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import here  # noqa: F401
import base
import decision
import forms
import numpy as np
from race_view import RaceView

Bet = tuple[str, int, int, int, int]


@dataclass(frozen=True)
class Plan:
    """買い方の決めごと。券種ごとの金額は、3連単の点数と、ほかの券種の1点あたりの円で決める。"""

    name: str = "標準"
    low: int = 2                      # 割安な馬を探す人気の帯
    high: int = 9
    partners: int = 6                 # 相手の頭数
    trifecta: int = 0                 # 3連単の点数の上限（0 = 形の全部の組）
    pick: str = "期待値"              # 点数を絞るときの並べ方（期待値・確率）
    trio: int = 0                     # 3連複の1点の円（0 = 買わない）
    wide: int = 0                     # ワイド ◎−○ の円
    quinella: int = 0                 # 馬連 ◎−○ の円
    exacta: int = 0                   # 馬単 ◎→○・○→◎ の1点の円
    favorite_top: bool = False        # 1番人気を ◎ にする（買い目は同じ。印だけが入れ替わる）


#: 予算ごとの形。どれも3連単を必ず入れる。
PLANS = {
    500: Plan("500円", partners=6, trifecta=3, wide=200),
    1000: Plan("1,000円", partners=6, trifecta=6, wide=200, quinella=200),
    2000: Plan("2,000円", partners=6, trifecta=12, wide=400, quinella=400),
    3000: Plan("3,000円", partners=6, trifecta=0, wide=300, quinella=300),
}


def cheap_horse(view: RaceView, low: int, high: int) -> int:
    """2〜9番人気の中で、いちばん割安な馬の位置。"""
    return forms.cheapest(view, low, min(high, len(view.numbers)))


def trifectas(view: RaceView, cheap: int, favorite: int, others: list[int], plan: Plan) -> list[tuple[int, ...]]:
    combos = [combo for x in others for combo in ((favorite, cheap, x), (favorite, x, cheap), (cheap, favorite, x), (cheap, x, favorite))]
    if not plan.trifecta or len(combos) <= plan.trifecta:
        return combos
    chance, price = view.chance("3連単"), view.price("3連単")
    score = [chance[combo] * (price[combo] if plan.pick == "期待値" else 1.0) for combo in combos]
    return [combos[at] for at in np.argsort(-np.array(score), kind="stable")[:plan.trifecta]]


def bets_of(view: RaceView, plan: Plan) -> tuple[list[Bet], int, int, list[int]]:
    """買い目と、割安な馬・1番人気・相手の位置。"""
    favorite, cheap = view.favorite, cheap_horse(view, plan.low, plan.high)
    others = forms.partners(view, (cheap, favorite))[:plan.partners]
    pair = [(cheap, favorite)]
    wanted = [("3連単", trifectas(view, cheap, favorite, others, plan), 100), ("3連複", [(cheap, favorite, x) for x in others], plan.trio), ("ワイド", pair, plan.wide),
              ("馬連", pair, plan.quinella), ("馬単", [(cheap, favorite), (favorite, cheap)], plan.exacta)]
    return [bet for ticket, combos, yen in wanted if yen and ticket in view.sold for bet in forms.bets(view, ticket, combos, yen)], favorite, cheap, others


def marks_of(view: RaceView, plan: Plan, bets: list[Bet], favorite: int, cheap: int, others: list[int]) -> dict[int, str]:
    """印。◎=割安な馬、○=1番人気、▲=相手の筆頭、☆=相手の中の大穴（単勝 20 倍以上でいちばん来そうな馬）、△=ほかの相手3頭まで、注=残りの相手と、相手に選んだが点数を絞って買っていない馬、
    消=相手にも選ばなかった人気馬（5番人気まで）。"""
    used = {number for bet in bets for number in bet[1:4] if number}
    partners = [x for x in others if int(view.numbers[x]) in used]
    out = {cheap: "○", favorite: "◎"} if plan.favorite_top else {cheap: "◎", favorite: "○"}
    longshot = next((x for x in partners[1:] if view.win[x] >= 20.0), None)
    names = iter(["▲", "△", "△", "△"])
    for x in partners:
        out[x] = "☆" if x == longshot else next(names, "注")
    for x in others:
        out.setdefault(x, "注")
    for x in np.flatnonzero(view.rank <= 5):
        out.setdefault(int(x), "消")
    return {int(view.numbers[x]): mark for x, mark in sorted(out.items())}


def pair_value(view: RaceView, cheap: int, favorite: int) -> float:
    """◎−○ の馬連の期待値の見込み。"""
    return float(view.chance("馬連")[cheap, favorite] * view.price("馬連")[cheap, favorite])


def hit_chance(view: RaceView, cheap: int, favorite: int, others: list[int]) -> float:
    """軸2頭の3連単（相手は決めた頭数の全部）のどれかが当たる確率の見込み。"""
    chance = view.chance("3連単")
    return float(sum(chance[favorite, cheap, x] + chance[favorite, x, cheap] + chance[cheap, favorite, x] + chance[cheap, x, favorite] for x in others))


#: 推奨度の区切り（軸2頭の3連単が当たる確率の見込み。「作る」の全レースの3等分点を丸めた値）。A=当たりやすい、B=ふつう、C=当たりにくい、D=オッズが無い・古いときの代替。
GRADE_EDGES = (0.045, 0.07)


#: 推奨度ごとの予算。当たりにくいレース（C）と、オッズの無いレース（D）は、買い目は必ず出すが金額と点数を小さくする。
STEPPED = {"A": 3000, "B": 3000, "C": 1000, "D": 500}


def grade_of(chance: float, fallback: bool) -> str:
    return "D" if fallback else "A" if chance >= GRADE_EDGES[1] else "B" if chance >= GRADE_EDGES[0] else "C"


def expected_return(view: RaceView, bets: list[Bet]) -> float:
    """買い目全体の回収率の見込み（確率 × 見積もりのオッズ。見込みは高めに出やすい）。"""
    at = {int(number): index for index, number in enumerate(view.numbers)}
    back = 0.0
    for ticket, a, b, c, yen in bets:
        combo = tuple(at[number] for number in (a, b, c) if number)
        back += yen * float(view.chance(ticket)[combo] * view.price(ticket)[combo])
    return back / sum(bet[4] for bet in bets)


def spare_bets(view: RaceView, favorite: int, cheap: int, budget: int) -> list[Bet]:
    """3連単も◎−○の券種も売られていないときの買い目（◎の複勝か単勝）。"""
    for ticket in ("馬単", "複勝", "単勝"):
        if ticket in view.sold:
            combo = (cheap, favorite) if ticket == "馬単" else (cheap,)
            return forms.bets(view, ticket, [combo], budget)
    return []


def decide(view: RaceView, budget: int | None = None, fallback: bool = False, favorite_top: bool = False) -> decision.Decision:
    """1レースの判断。``budget`` を省くと、推奨度ごとの予算（STEPPED）。``fallback`` は、オッズが無い・古いために売れ方の見込みを使ったとき（kind=代替）。"""
    _, favorite, cheap, others = bets_of(view, PLANS[3000])
    chance = hit_chance(view, cheap, favorite, others)
    grade = grade_of(chance, fallback)
    budget = budget or STEPPED[grade]
    plan = replace(PLANS[budget], favorite_top=favorite_top)
    bets = bets_of(view, plan)[0] or spare_bets(view, favorite, cheap, budget)
    value = expected_return(view, bets) if not fallback else float("nan")
    reasons = [f"軸の割安な馬 {view.numbers[cheap]}番: {'売れ方の見込みが2〜9番手の馬' if fallback else '2〜9番人気'}の中で、勝つ確率（{view.p1[cheap]:.0%}）が売れ方（{view.share[cheap]:.0%}）に比べていちばん高い",
               f"軸の{'売れ方の見込みで1番手' if fallback else '1番人気'} {view.numbers[favorite]}番（勝つ確率 {view.p1[favorite]:.0%}）", f"軸2頭の3連単が当たる見込みは {chance:.0%}"]
    if fallback:
        reasons.append("オッズが無い・古いため、材料から見込んだ売れ方で組んだ代替の買い目")
    elif value < 1.0:
        reasons.append(f"期待値は低い（回収率の見込み {value:.0%}）。必ず買い目を出すレースなので、出している")
    return decision.Decision(view.race_id, base.KOCHI_FINAL, marks_of(view, plan, bets, favorite, cheap, others), bets, decision.FALLBACK if fallback else decision.NORMAL, grade, reasons)
