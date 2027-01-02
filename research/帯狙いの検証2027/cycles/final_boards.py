"""元DB の写しから、期間の確定オッズの板と払戻を読んで、組の表（``ComboYear``）にする。"""

from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from yosou.shared.betting import TicketType
from yosou.shared.repository import FinalOddsRepository, PayoutRepository, RaceDayRange

from ..analysis.combo_year import ComboYear

#: 券種の名前 → 元DB の券種（どちらも3頭の組。組番は馬番2桁 × 3）。
KINDS = {"3連単": TicketType.TRIFECTA, "3連複": TicketType.TRIO}
_SIZE = 3


class FinalBoards:
    """``read`` は、券種 ``kind``（``KINDS`` の名前）の、``first``〜``last``（開催日。両端を含む）の全部のレースの組の表を返す。

    - 行は、確定オッズ（データ区分 4・5）のある組。``payout`` は 100円あたりの払戻（外れは 0）。払戻の届いていないレースは入れない。
    - ``q`` は、オッズの逆数をレースで合計 1 にそろえた市場の確率。印・人気・予想の比の列は 0 で埋める（使わない）。
    研究がとっておいた年ごとの組の表（``ComboYearCache``・``ticket_boards``）と同じ形なので、同じ数え方の関数に渡せる。
    障害のレースも入る（馬ごとの点数が無いので、点数を付けるところ ``attach_scores`` で落ちる）。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def read(self, kind: str, first: date, last: date) -> ComboYear:
        days, ticket = RaceDayRange(first, last), KINDS[kind]
        return combo_table(FinalOddsRepository(self._con, ticket).read(days), PayoutRepository(self._con, ticket).read(days))


def combo_table(odds: pd.DataFrame, payouts: pd.DataFrame) -> ComboYear:
    """確定オッズ（race_id・combo・odds）と払戻（race_id・combo・yen）から、組の表を作る。同じ組の払戻が2行あれば足す。払戻のあるレースが無ければ ``ValueError``。"""
    paid = payouts.groupby(["race_id", "combo"], as_index=False)["yen"].sum()
    board = odds[odds["race_id"].isin(paid["race_id"]) & (odds["odds"] > 0)].merge(paid, on=["race_id", "combo"], how="left")
    if board.empty:
        raise ValueError("払戻のあるレースの確定オッズが、その期間に無い")
    board = board.sort_values(["race_id", "combo"], kind="stable").reset_index(drop=True)
    rids, starts = np.unique(board["race_id"].to_numpy(dtype=np.int64), return_index=True)
    inverse = 1.0 / board["odds"].to_numpy(dtype=np.float64)
    ends = np.append(starts, len(board))
    market = inverse / np.repeat(np.add.reduceat(inverse, starts), np.diff(ends))
    numbers = board["combo"].to_numpy(dtype=np.int64)
    blank, marks = np.zeros(len(board), dtype=np.float32), np.zeros((len(board), _SIZE), dtype=np.uint8)
    dates = pd.to_datetime(pd.Series(rids // 10**8).astype(str), format="%Y%m%d").to_numpy(dtype="datetime64[D]")
    return ComboYear(int(rids[0] // 10**12), rids, ends.astype(np.int64), dates,
                     board["odds"].to_numpy(dtype=np.float32), board["yen"].fillna(0.0).to_numpy(dtype=np.float32), market.astype(np.float32), blank, blank,
                     np.column_stack([numbers // 10**4, numbers // 10**2 % 10**2, numbers % 10**2]).astype(np.uint8), marks, marks)
