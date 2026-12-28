"""続く n レースの回収率が、運だけでどれだけぶれるかを、着順を何度も引き直して数える部品。

1レースの着順（1着・2着・3着）を、次の世界のどれかから引き、確定オッズで払い戻す。同じ着順で全券種をまとめて精算するので、券種を組み合わせた買い方のぶれがそのまま出る。

- 締め切りの予想: 締め切りのオッズまで知っている予想と、締め切りの市場を、いちばん合う重みで混ぜた確率が正しい（informed.py）。当たり具合がいちばん良いので、いちばん当てになる見込み。
- 予想: 決めた方式の予想の確率がそのまま正しい。
- 直した予想: 予想の「売れ方からのずれ」を 1.2 倍にした確率が正しい（もう見た期間では、こちらのほうが当たり具合が良かった。k25_forecast_check.py）。
- 市場: 締め切りの市場（3連単の確定オッズの割合）が正しい。予想に力が無いときの見込み。
"""

from __future__ import annotations

from itertools import permutations

import cases as case_table
import here  # noqa: F401
import informed
import numpy as np
import pandas as pd
import repaired_view
import stage_model
import tally
from cases import Case
from tally import Form

DRAWS, PER_RACE = 20000, 4000
WORLDS = {"締め切りの予想": "締め切りのオッズまで知っている予想が正しい（いちばん当てになる）", "予想": "買う時刻の予想の確率がそのまま正しい", "直した予想": "予想のずれを 1.2 倍に直した確率が正しい", "市場": "締め切りの市場が正しい（予想に力が無い）"}
WIDER = 1.2          # 直した予想で、売れ方からのずれに掛ける倍率


def order_in(case: Case, world: str) -> np.ndarray:
    """その世界での、着順の確率（1着 i・2着 j・3着 k）。"""
    if world == "締め切りの予想":
        return informed.blended(case)
    if world == "予想":
        return case.view.order
    if world == "市場":
        return case_table.close_chance(case, "3連単")
    first, later = repaired_view.stages(case.view)
    market = np.log(case.view.share)
    return stage_model.order_from_scores(market + WIDER * (first - market), *[market + WIDER * (later - market)] * 2)


def payoff(case: Case, lines: list[tally.Line]) -> np.ndarray:
    """着順（1着 i・2着 j・3着 k）ごとの、1レースの払戻（円）。"""
    count = len(case.view.numbers)
    out = np.zeros((count,) * 3)
    for ticket, combos, yen in lines:
        price = np.nan_to_num(case.final[ticket]) * tally.OVER_LOW.get(ticket, 1.0) * yen
        for combo in combos:
            value = price[combo]
            if ticket == "3連単":
                out[combo] += value
            elif ticket == "3連複":
                for order in permutations(combo):
                    out[order] += value
            elif ticket == "馬単":
                out[combo] += value
            elif ticket == "馬連":
                out[combo[0], combo[1]] += value
                out[combo[1], combo[0]] += value
            elif ticket == "単勝":
                out[combo[0]] += value
            elif ticket == "枠連":
                out += frame_hits(case, combo)[:, :, None] * value
            else:
                out += inside(count, combo) * value
    return out


def inside(count: int, combo: tuple[int, ...]) -> np.ndarray:
    """複勝・ワイド: 組の馬が全部3着以内に入る着順。"""
    spots = np.indices((count,) * 3)
    return np.all([(spots == at).any(axis=0) for at in combo], axis=0)


def frame_hits(case: Case, combo: tuple[int, ...]) -> np.ndarray:
    first, second = np.meshgrid(case.view.frames - 1, case.view.frames - 1, indexing="ij")
    return ((first == combo[0]) & (second == combo[1])) | ((first == combo[1]) & (second == combo[0]))


class Lottery:
    """1つの買い方の、レースごとの払戻を前もって何度も引いておき、続く n レースの回収率をくじ引きで作る。"""

    def __init__(self, table: list[Case], form: Form, world: str, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        paid, cost, hope = [], [], []
        for case in table:
            lines = form(case)
            stake = sum(len(combos) * yen for _, combos, yen in lines)
            if not stake:
                continue
            chance, back = order_in(case, world).ravel(), payoff(case, lines).ravel()
            edges = np.cumsum(chance / chance.sum())
            paid.append(back[np.minimum(np.searchsorted(edges, self.rng.random(PER_RACE)), len(back) - 1)])
            cost.append(stake)
            hope.append((chance * back).sum() / chance.sum())
        self.paid, self.cost, self.hope = np.array(paid, dtype=np.float32), np.array(cost, dtype=float), np.array(hope)

    @property
    def expected(self) -> float:
        """見込みの回収率（くじ引きをしない、そのままの平均）。"""
        return float(self.hope.sum() / self.cost.sum())

    def whole(self) -> np.ndarray:
        """渡したレース全部の回収率を ``PER_RACE`` 回（レースは引き直さず、着順だけを引き直す）。実際の成績が運のどのあたりかを見るために使う。"""
        return self.paid.sum(axis=0, dtype=float) / self.cost.sum()

    def rates(self, length: int) -> np.ndarray:
        """続く ``length`` レースの回収率を ``DRAWS`` 回。レースも着順も引き直す。"""
        races, turns = self.rng.integers(0, len(self.cost), (DRAWS, length)), self.rng.integers(0, PER_RACE, (DRAWS, length))
        return self.paid[races, turns].sum(axis=1) / self.cost[races].sum(axis=1)


def table_of(table: list[Case], plans: dict[str, Form], lengths: tuple[int, ...] = (100, 148, 500)) -> pd.DataFrame:
    rows = []
    for name, form in plans.items():
        for world in WORLDS:
            lottery = Lottery(table, form, world)
            for length in lengths:
                found = lottery.rates(length)
                rows.append({"買い方": name, "正しいのは": world, "レース": length, "見込み": lottery.expected, "下": np.quantile(found, 0.025), "上": np.quantile(found, 0.975), "100%を割る割合": (found < 1).mean(), "80%以下の割合": (found <= 0.8).mean()})
    return pd.DataFrame(rows)
