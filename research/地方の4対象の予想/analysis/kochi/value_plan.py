"""改善の案「期待値の高い組を選ぶ」: 軸を決めずに、全部の組から、期待値（当たる確率 × 見積もりのオッズ）の高い順に買う。1番人気は、期待値の高い組に入ったときだけ買う。どのレースでも必ず買い目を出す。

買い目: ワイド 3点（各 500 円）・3連複 10点と3連単 5点（各 100 円）。当たる確率は買う時刻の予想、見積もりのオッズは買う時刻の単勝の売れ方から出した値（どちらも、決めた方式と同じもの）。
印: 買い目に入っている金額の多い順に ◎○▲、続く3頭を △、残りの買う馬を 注。△ と 注 の中で、単勝 20 倍以上の馬がいれば、金額のいちばん多い1頭を ☆ にする。
　　消 = 5番人気までで買わない馬のうち、予想の勝つ確率が売れ方より低い馬。
推奨度: ワイド3点のどれかが当たる見込み（確率の合計）で A・B・C。金額は変えない（見込みの回収率は、どの区分でも同じくらいのため）。
買う時刻のオッズが無いとき（D）は、ほかの案と同じ買い目にする（few_plan.py）。
"""

from __future__ import annotations

import few_plan
import forms
import here  # noqa: F401
import base
import decision
import numpy as np
import strategy
from few_plan import LIVE, LONGSHOT, Plan
from race_view import RaceView
from strategy import Bet

Line = tuple[str, list[tuple[int, ...]], int]
#: 券種 → （点数, 1点の円）。
POINTS = {"ワイド": (3, 500), "3連複": (10, 100), "3連単": (5, 100)}
#: 推奨度の区切り（ワイド3点のどれかが当たる見込み。「作る」の全レースの3等分点を丸めた値）。
GRADE_EDGES = (0.18, 0.28)
NAMES = ("◎", "○", "▲", "△", "△", "△")
#: 組む券種がどれも売られていないときに使う形。
SPARE = Plan(few_plan.ANY, few_plan.ANY)


def lines_of(view: RaceView) -> list[Line]:
    """（券種, 組の位置, 1点の円）の並び。"""
    return [(ticket, forms.best(view, ticket, count, "期待値"), yen) for ticket, (count, yen) in POINTS.items()]


def bets_of(view: RaceView) -> list[Bet]:
    """売っている券種だけの買い目。どれも売られていなければ、売っているものを 100 円ずつ。"""
    found = [bet for ticket, combos, yen in lines_of(view) if ticket in view.sold for bet in forms.bets(view, ticket, combos, yen)]
    return found or few_plan.sure_bets(view, SPARE, few_plan.ANY, False)


def grade_of(view: RaceView) -> tuple[str, float]:
    """推奨度と、ワイド3点のどれかが当たる見込み（確率の合計。3着以内は3頭なので、2点以上が一緒に当たることもある）。"""
    chance = float(sum(view.chance("ワイド")[combo] for combo in forms.best(view, "ワイド", POINTS["ワイド"][0], "期待値")))
    return ("A" if chance >= GRADE_EDGES[1] else "B" if chance >= GRADE_EDGES[0] else "C"), chance


def amounts_of(bets: list[Bet]) -> dict[int, int]:
    """馬番 → その馬の入った買い目の金額の合計。"""
    out: dict[int, int] = {}
    for _, *combo, yen in bets:
        out |= {number: out.get(number, 0) + yen for number in combo if number}
    return out


def marks_of(view: RaceView, bets: list[Bet]) -> dict[int, str]:
    amount = amounts_of(bets)
    at = {int(number): index for index, number in enumerate(view.numbers)}
    order = sorted(amount, key=lambda number: (-amount[number], -view.top3[at[number]], number))
    out = dict(zip(order, (*NAMES, *["注"] * len(order))))
    longshot = next((number for number in order[3:] if view.win[at[number]] >= LONGSHOT), None)
    if longshot is not None:
        out[longshot] = "☆"
    danger = [int(view.numbers[spot]) for spot in np.flatnonzero((view.rank <= 5) & (view.value < 1.0))]
    return dict(sorted((out | {number: "消" for number in danger if number not in out}).items()))


def reasons_of(view: RaceView, bets: list[Bet], marks: dict[int, str], chance: float) -> list[str]:
    best = next(number for number, mark in marks.items() if mark == "◎")
    spot, favorite = view.numbers.tolist().index(best), int(view.numbers[view.favorite])
    bought = marks.get(favorite, "消") != "消"
    out = [f"◎ {best}番（{view.rank[spot]}番人気）: 買い目 {len(bets)} 点のうち {sum(best in bet[1:4] for bet in bets)} 点に入っている、金額のいちばん多い馬。3着以内に来る見込み {view.top3[spot]:.0%}",
           "軸を決めずに、全部の組から、期待値（当たる確率 × 見積もりのオッズ）の高い順に選んだ",
           f"1番人気の {favorite}番は、期待値の高い組に{'入ったので買う' if bought else '入らなかったので買わない'}",
           f"ワイドのどれかが当たる見込みは {chance:.0%}（推奨度の元）"]
    value = strategy.expected_return(view, bets)
    return [*out, f"期待値は低い（回収率の見込み {value:.0%}）。必ず買い目を出すレースなので、出している"] if round(value, 2) < 1.0 else out


def decide(view: RaceView, odds_from: str = LIVE) -> decision.Decision:
    """1レースの判断。``odds_from`` は、オッズが 買う時刻・古い・無い のどれか。"""
    if odds_from != LIVE:
        return few_plan.decide(view, SPARE, odds_from)
    bets, (grade, chance) = bets_of(view), grade_of(view)
    marks = marks_of(view, bets)
    return decision.Decision(view.race_id, base.KOCHI_FINAL, marks, bets, decision.NORMAL, grade, reasons_of(view, bets, marks, chance))
