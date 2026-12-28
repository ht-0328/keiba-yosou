"""買う・買わないに関係なく、当たる確率の下限を満たす全部の組で、見込みの期待値と実際の払戻を比べる部品。

買った組は数千点しかなく、回収率は少ない高配当で大きく動く。全部の組（数万点）で見れば、「期待値の高い組ほど本当に払い戻しが多いか」を、運に左右されにくい形で確かめられる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import runs  # noqa: F401
import base
import evaluate_final as last
import slices

EDGES = [0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
NAMES = ["0.4〜0.6", "0.6〜0.8", "0.8〜1.0", "1.0〜1.25", "1.25〜1.5", "1.5〜2.0", "2.0以上"]


def whole(table: pd.DataFrame) -> pd.DataFrame:
    """組の表のうち、買う券種で、確率の下限を満たし、払戻が分かる組。``期間`` と、期待値の ``帯`` を付ける。"""
    floors = {ticket: floor for ticket, (floor, _, _) in last.strategy.PLAN.tickets.items()}
    some = table[table["back"].notna() & (table["p"] >= table["ticket"].map(floors))]
    dates = pd.to_datetime(some["race_id"].str[:8]).dt.strftime("%Y-%m-%d")
    period = dates.map({date: base.period_of(base.BANEI, date) for date in dates.unique()})
    return some.assign(期間=period, 帯=pd.cut(some["ev"], [*EDGES, np.inf], right=False, labels=NAMES).astype(object))


def bands(some: pd.DataFrame) -> pd.DataFrame:
    """帯 × 期間 の、点と回収率。"""
    return some.dropna(subset=["帯"]).groupby(["帯", "期間"]).agg(点=("back", "size"), 回収率=("back", "mean")).unstack("期間").reindex(NAMES)


def fitted(some: pd.DataFrame, values: np.ndarray, bend: bool = False, rounds: int = 1000, seed: int = 1228) -> dict[str, float]:
    """払戻 = 切片 + 傾き × 期待値（``bend`` なら期待値の2乗も）を当てはめて、期待値が ``values`` の組の払戻の平均を見積もる。

    散らばりの大きい高い組ほど軽く見る。幅は、開催日を引き直した 95%。
    """
    powers = range(3 if bend else 2)
    inputs, goal = np.stack([some["ev"].to_numpy(float) ** power for power in powers]), some["back"].to_numpy(float)
    weight = 1 / (some["ev"].clip(lower=0.3) * some["odds_hat"]).to_numpy(float)
    day, days = pd.factorize(some["race_id"].str[:8])
    square = np.stack([[np.bincount(day, weight * one * other, len(days)) for other in inputs] for one in inputs])      # 入力 × 入力 × 日
    cross = np.stack([np.bincount(day, weight * one * goal, len(days)) for one in inputs])
    at = np.array([np.mean(np.asarray(values, float) ** power) for power in powers])
    solve = lambda pick: np.linalg.solve(square[..., pick].sum(axis=-1), cross[:, pick].sum(axis=-1))
    line, rng = solve(np.arange(len(days))), np.random.default_rng(seed)
    low, high = np.quantile([solve(rng.integers(0, len(days), len(days))) @ at for _ in range(rounds)], [0.025, 0.975])
    return {"組": len(some), "切片": line[0], "傾き": line[1], "見積もり": float(line @ at), "幅の下": float(low), "幅の上": float(high)}


def by_period(some: pd.DataFrame, bets: pd.DataFrame, bend: bool = False) -> dict[str, dict[str, float]]:
    """期間ごとの当てはめ。``bets`` は買った組（その期待値の所での払戻を見積もる）。"""
    bought = bets[bets["stake"] > 0]
    pairs = {period: (some[some["期間"] == period], bought[bought["期間"] == period]) for period in slices.PERIODS if (some["期間"] == period).any()}
    return {name: fitted(part, mine["ev"].to_numpy(float), bend) for name, (part, mine) in {**pairs, "3期間": (some, bought)}.items()}
