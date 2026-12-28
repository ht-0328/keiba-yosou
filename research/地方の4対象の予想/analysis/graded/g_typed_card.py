"""1レースの Card（買う時刻に見えている表）から、型を入れた確率の組の表を作る。並行記録の案と、その過去の確かめが同じこれを使う（ファイルや時計を読まない）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import g_price as price
import tickets
from g_card import Card, runners
from g_typed import Typed

COMBO = ["ticket", "a", "b", "c"]


@dataclass(frozen=True)
class TypedCard:
    """走る馬の表（place = 複勝の対象に入る確率）と、組の表（p = 当たる確率・price = オッズ・seen = 買う時刻に見えたオッズか・value = 期待値）。"""

    horses: pd.DataFrame
    board: pd.DataFrame

    @classmethod
    def of(cls, card: Card, distance: int, model: Typed, frames: pd.DataFrame) -> "TypedCard | None":
        """``frames`` は、そのレースの買う時刻の枠連のオッズ（a・b・odds）。オッズが使えないレースは None（仮のオッズで埋めない）。"""
        table, usable = runners(card)
        if not usable:
            return None
        table = table.assign(is_jra=table["is_jra"].astype(bool), distance=distance, venue=card.race_id[8:10])
        table["side_rank"] = table.groupby("is_jra")["m"].rank(ascending=False, method="first").astype(int)
        numbers, gates = table["horse_no"].to_numpy(int), table["frame"].to_numpy(int)
        order = model.order(table)
        table["place"] = order.sum(axis=(1, 2)) + order.sum(axis=(0, 2)) + (order.sum(axis=(0, 1)) if len(table) >= tickets.PLACE_THREE_FROM else 0.0)
        board = tickets.probabilities(order, numbers, gates, card.sold)
        market = price.race_table(table["m"].to_numpy(float), numbers, gates, card.sold, tuple(card.params["market_powers"])).rename(columns={"p": "q"})
        board = board.merge(market, on=COMBO)
        guess = price.estimate(board, {ticket: np.array(value) for ticket, value in card.params["curve"].items()})
        low = table.loc[table["place_low"] > 0, ["horse_no", "place_low"]].set_axis(["a", "odds"], axis=1).assign(ticket="複勝", b=0, c=0)
        known = pd.concat([frames[["a", "b", "odds"]].assign(ticket="枠連", c=0), low], ignore_index=True).astype({"a": int, "b": int, "odds": float})
        odds = board.merge(known, how="left", on=COMBO)["odds"]
        board = board.assign(price=odds.fillna(pd.Series(guess, index=board.index)), seen=odds.notna()).drop(columns="q")
        return cls(table, board.assign(value=board["p"] * board["price"]))

    def top(self, ticket: str, count: int, column: str = "p", floor: float = 0.0) -> pd.DataFrame:
        """その券種の組を ``column`` の高い順に ``count`` 点。``floor`` は、いちばん当たりやすい組の何倍以上の見込みがある組だけを残すか。"""
        table = self.board[self.board["ticket"] == ticket]
        likely = table[table["p"] >= floor * table["p"].max()]
        return likely.sort_values([column, "a", "b", "c"], ascending=[False, True, True, True], kind="stable").head(count)
