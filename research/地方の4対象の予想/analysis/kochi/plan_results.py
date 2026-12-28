"""改善の案3つ（candidates_live.py）と決めた方式を、もう見た3期間の全レースに当てた成績を数える部品。

並行記録が呼ぶのと同じ関数を、同じ形の入力（seen_boards.boards）に当てる。除外馬を足すことも、代替の買い目も入った、そのままの成績になる。
"""

from __future__ import annotations

import backtest
import candidates_live
import few_horses
import few_plan
import here  # noqa: F401
import decision
import numpy as np
import pandas as pd
import plans
import report
import seen_boards
import seen_periods
import shapes
import tally
import value_plan
from cases import Case
from few_plan import Plan
from tally import Form

DECIDED = "決めた方式"
LATE = "18か月（2025-07〜2026-12）"
SCOPES = (*seen_periods.PERIODS, "3期間の合計", LATE)
LATE_FROM = "2025-07-01"
DRAWS = 4000


def decisions(minutes: int, boards: dict[str, backtest.Board]) -> dict[str, dict[str, list[decision.Decision]]]:
    """方式 → 期間 → 全レースの判断。"""
    made = {DECIDED: {period: backtest.decided(board) for period, board in boards.items()}}
    return made | {name: {period: function(minutes, board)[0] for period, board in boards.items()} for name, function in candidates_live.CANDIDATES.items()}


def settled(boards: dict[str, backtest.Board], made: dict[str, list[decision.Decision]]) -> pd.DataFrame:
    """1つの方式の、1点ずつの精算（3期間をつなぐ）。"""
    return pd.concat([seen_boards.settled(board, decision.bet_table(made[period])).assign(period=period) for period, board in boards.items()], ignore_index=True)


def by_race(done: pd.DataFrame) -> pd.DataFrame:
    return done.groupby("race_id").agg(date=("date", "first"), period=("period", "first"), grade=("confidence", "first"), kind=("kind", "first"), stake=("stake", "sum"), back=("paid", "sum"), top=("paid", "max"), points=("stake", lambda part: (part > 0).sum())).reset_index()


def within(races: pd.DataFrame, scope: str) -> pd.DataFrame:
    return races if scope == "3期間の合計" else races[races["date"] >= LATE_FROM] if scope == LATE else races[races["period"] == scope]


def line(races: pd.DataFrame, scope: str) -> list[str]:
    found = tally.figures(within(races, scope))
    return [scope, f"{found['レース']}", f"{found['点数']:.1f}", f"{found['1レースの円']:,.0f}", f"{found['的中率']:.1%}", f"{found['回収率']:.1%}", f"{found['下']:.0%}〜{found['上']:.0%}", f"{found['5件除く']:.1%}", f"{found['最大連敗']}", f"{found['最大の落ち込み']:,.0f}",
            f"{within(races, scope)['back'].sum() - within(races, scope)['stake'].sum():+,.0f}", f"{found['赤字の的中']:.0%}"]


LINE_HEAD = ["方式", "期間", "レース", "点数", "1レースの円", "的中率", "回収率", "95%の幅", "上位5件を除く", "最大連敗", "最大の落ち込み（円）", "純利益（円）", "買った額より少ない当たり"]


def gap(mine: pd.DataFrame, other: pd.DataFrame, seed: int = 0) -> tuple[float, float, float]:
    """同じレースでの回収率の差（mine − other）と、レースを引き直したときの95%の幅。"""
    both = mine.set_index("race_id")[["stake", "back"]].join(other.set_index("race_id")[["stake", "back"]], rsuffix="_other", how="inner").to_numpy(float)
    pick = np.random.default_rng(seed).integers(0, len(both), (DRAWS, len(both)))
    total = both[pick].sum(axis=1)
    drawn = total[:, 1] / np.clip(total[:, 0], 1, None) - total[:, 3] / np.clip(total[:, 2], 1, None)
    whole = both.sum(axis=0)
    return float(whole[1] / whole[0] - whole[3] / whole[2]), float(np.quantile(drawn, 0.025)), float(np.quantile(drawn, 0.975))


def full(title: str, boards: dict[str, backtest.Board], made: dict[str, list[decision.Decision]], scope: str) -> report.Result:
    """利用者の指示の「必ず提出する検証結果」の項目どおりの成績。"""
    races = pd.concat([board.races for board in boards.values()], ignore_index=True)
    races = races[races["date"] >= LATE_FROM] if scope == LATE else races
    bets = decision.bet_table([one for part in made.values() for one in part])
    return report.evaluate(title, races, bets[bets["race_id"].isin(set(races["race_id"]))], next(iter(boards.values())).book)


def amounts_for(plan: Plan, case: Case) -> few_plan.Amounts:
    return plan.unlikely if plans.unlikely(case.view) else plan.likely


def form_of(plan: Plan, order=lambda view: few_horses.cheap_order(view)[:3]) -> Form:
    """案の買い目を、形の関数にしたもの（ぶれの計算と、並べ方だけを替えた比べに使う）。"""
    return lambda case: few_plan.lines_of(case.view, order(case.view), amounts_for(plan, case), plan.two_axis)


def candidate_forms() -> dict[str, Form]:
    """案の名前 → 形の関数（買う時刻のオッズのあるレース用）。"""
    return {**{name: form_of(plan) for name, plan in candidates_live.PLANS.items()}, candidates_live.BY_VALUE: lambda case: value_plan.lines_of(case.view)}


def popular_forms() -> dict[str, Form]:
    """案と同じ組み方を、人気順でしたもの（比べる相手）。期待値の順の案は、売れている組の順に同じ点数。"""
    return {**{name: by_popularity(plan) for name, plan in candidates_live.PLANS.items()}, candidates_live.BY_VALUE: shapes.add(*[shapes.most_sold(ticket, count, yen) for ticket, (count, yen) in value_plan.POINTS.items()])}


def by_popularity(plan: Plan) -> Form:
    """同じ組み方を、2〜4番人気の3頭でしたもの（比べる相手）。"""
    return form_of(plan, lambda view: [int(at) for at in np.argsort(view.rank, kind="stable")][1:4])
