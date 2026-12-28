"""買う時刻に見えている1レースの材料（馬番・枠・単勝・複勝・着順の確率・見積もりのオッズ）。買い方はこれだけを見て決める。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import here  # noqa: F401
import numpy as np
import pandas as pd

import pool_price
import stage_model

PLACE_THREE_FROM = 8


@dataclass
class RaceView:
    race_id: str
    numbers: np.ndarray                    # 馬番（小さい順）
    frames: np.ndarray
    win: np.ndarray                        # 買う時刻の単勝オッズ
    place_low: np.ndarray                  # 買う時刻の複勝オッズの低いほう（無ければ NaN）
    order: np.ndarray                      # 予想: 1着 i・2着 j・3着 k の確率
    powers: dict[str, np.ndarray]          # 券種 → 売れ方の指数（pool_price.fit の答え）
    sold: Collection[str]
    facts: dict[str, float] = field(default_factory=dict)          # レースの条件など

    def __post_init__(self) -> None:
        share = 1.0 / self.win
        self.share = share / share.sum()
        self.rank = pd.Series(self.win).rank(method="first").to_numpy().astype(int)
        self.p1 = self.order.sum(axis=(1, 2))
        self.p2 = self.order.sum(axis=(0, 2))
        self.p3 = self.order.sum(axis=(0, 1))
        self.top3 = self.p1 + self.p2 + self.p3
        self.value = self.p1 / self.share
        self._chance: dict[str, np.ndarray] = {}
        self._price: dict[str, np.ndarray] = {}

    @property
    def favorite(self) -> int:
        """そのときの1番人気の位置。"""
        return int(np.argmin(self.rank))

    def chance(self, ticket: str) -> np.ndarray:
        """当たる確率の表（馬の位置で引く。枠連は使わない）。"""
        if ticket not in self._chance:
            table = pool_price.collapse(self.order, ticket)
            self._chance[ticket] = self.p1 + self.p2 if ticket == "複勝" and len(self.numbers) < PLACE_THREE_FROM else table
        return self._chance[ticket]

    def price(self, ticket: str) -> np.ndarray:
        """締め切り後のオッズの見積もり。単勝と複勝は、いま見えているオッズ。"""
        if ticket not in self._price:
            if ticket == "単勝":
                self._price[ticket] = self.win
            elif ticket == "複勝":
                self._price[ticket] = self.place_low
            else:
                table = pool_price.collapse(pool_price.order_share(self.share, self.powers[ticket]), ticket)
                whole = {"ワイド": 3.0}.get(ticket, 1.0)          # ワイドは当たりが3組あるので、割合の合計は 3
                share = table / table[np.triu_indices(len(table), 1)].sum() if ticket in ("馬連", "ワイド") else table / (table.sum() / 6 if ticket == "3連複" else table.sum())
                self._price[ticket] = np.divide(pool_price.RATE[ticket] / whole, share, out=np.zeros_like(share), where=share > 0)
        return self._price[ticket]


def views(rows: pd.DataFrame, scores: pd.DataFrame, powers: dict[int, dict[str, np.ndarray]], sold: dict[str, set[str]], facts: list[str] = ()) -> list[RaceView]:
    """馬の表（market.finals の出力）と点数から、レースごとの材料を作る。``powers`` は 年 → 券種 → 指数。"""
    merged = rows.merge(scores, on=["race_id", "horse_no"], how="inner").sort_values(["race_date", "race_id", "horse_no"])
    out = []
    for race, part in merged.groupby("race_id", sort=False):
        order = stage_model.order_from_scores(*[part[name].to_numpy() for name in ("s1", "s2", "s3")])
        out.append(RaceView(race, part["horse_no"].to_numpy().astype(int), part["frame"].to_numpy().astype(int), part["odds"].to_numpy(), part["place_low"].to_numpy(dtype=float),
                            order, powers[int(race[:4])], sold[race], {name: float(part[name].iloc[0]) for name in facts}))
    return out
