"""高知ファイナルの改善の案: 並行記録が、決めた方式と同じ入力から、別の方式の名前で記録する（docs/改善研究の決まり.md・parallel/live_candidates.py）。

決めた方式（strategy.decide）は変えない。案は3つ。どれも全レースで買い目を出し、3連単を必ず1点以上入れる。
- 2頭軸で相手を2頭に絞る: 決めた方式と同じ軸2頭（割安な馬と1番人気）のまま、相手を割安な順の2頭にして、3連単を24点から8点に減らし、3連複とワイドに回す。
- 1頭軸に単勝を足す: 軸を1番人気の1頭だけにして、割安な順の3頭へ、ワイド・3連複・3連単を買い、割安な順の2頭の単勝を足す（当たる回数を増やす形）。
- 期待値の高い組を選ぶ: 軸を決めずに、全部の組から、期待値の高い順に、ワイド・3連複・3連単を買う（1番人気に頼らない形。value_plan.py）。
上の2つは「割安な馬と1番人気がそろって来る」ことに頼り、3つめは頼らない。どちらが続くかを、並行記録で見分けるために、違う種類を並べてある。
決めた方式と違うところがほかに2つある: 買う時刻に見えていた馬を（あとで除外になっても）落とさない。買う時刻のオッズが無いときは、複勝2点と3連単1点にする（馬は、もっと前に発表されたオッズがあればそれで、無ければ材料から見込んだ売れ方で選ぶ）。
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import few_plan
import here  # noqa: F401
import backtest
import decision
import repaired_view
import snapshot
import value_plan
from few_plan import Amounts, Plan
from race_view import RaceView

#: これより前に発表されたオッズは使わない（買う時刻からの分）。
OLDEST = 120.0
#: 1番人気と割安な馬で組む案（few_plan.py）。推奨度 A・B のときと C のときの、1点の円。
PLANS = {
    "2頭軸で相手を2頭に絞る": Plan(Amounts(wide=600, quinella=300, trio=200, trifecta=100), Amounts(wide=300, quinella=100, trio=100, trifecta=100, points=4), two_axis=True),
    "1頭軸に単勝を足す": Plan(Amounts(win=300, wide=300, trio=200, trifecta=100), Amounts(win=300, wide=100, trio=100, trifecta=100, points=2)),
}
BY_VALUE = "期待値の高い組を選ぶ"
Made = tuple[list[decision.Decision], dict[str, str]]
Decide = Callable[[RaceView, str], decision.Decision]


def few(plan: Plan) -> Decide:
    return lambda view, odds_from: few_plan.decide(view, plan, odds_from)


#: 案の名前 → 1レースの判断（材料, オッズの出どころ）。
DECIDES: dict[str, Decide] = {**{name: few(plan) for name, plan in PLANS.items()}, BY_VALUE: value_plan.decide}


def as_seen(view: RaceView, fallback: bool, seen: snapshot.Snapshot | None) -> tuple[RaceView, str]:
    """買う時刻に見えていたとおりに直した材料と、オッズの出どころ。"""
    if not fallback:
        return (repaired_view.with_missing(view, seen) if seen else view), few_plan.LIVE
    old = repaired_view.with_old_odds(view, seen) if seen and seen.age <= OLDEST else None
    return (old, few_plan.OLD) if old else (view, few_plan.NOTHING)


def every_race(decide: Decide, minutes: int, board: backtest.Board) -> Made:
    """全レースの（判断, 作れなかったレース → 理由）。検査に通らない判断が1つでもあれば止める。"""
    seen, made = snapshot.read(minutes, board.races), []
    for view, fallback in board.views:
        now, odds_from = as_seen(view, fallback, seen.get(view.race_id))
        found = decide(now, odds_from)
        wrong = decision.problems(found, dict(zip(now.numbers.tolist(), now.frames.tolist())), now.sold)
        if wrong:
            raise ValueError(f"{view.race_id}: {wrong}")
        made.append(found)
    return made, {}


CANDIDATES: dict[str, Callable[[int, backtest.Board], Made]] = {name: partial(every_race, decide) for name, decide in DECIDES.items()}
