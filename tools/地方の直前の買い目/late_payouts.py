"""成績を数えるのに使う、券種ごとの確定の払戻の表。"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import pandas as pd

from .repository import (
    ExactaPayoutRepository,
    QuinellaPayoutRepository,
    TrifectaPayoutRepository,
    TrioPayoutRepository,
    WidePayoutRepository,
    WinPayoutRepository,
)


@dataclass(frozen=True)
class LatePayouts:
    """``wins`` は単勝（``race_id``・``horse_no``・``payout``）、``exactas``・``quinellas``・``wides`` は馬単・馬連・ワイド
    （``race_id``・``first``・``second``・``payout``）、``trifectas``・``trios`` は 3連単・3連複（``race_id``・``first``・``second``・``third``・``payout``）。
    払戻は 100円あたりの円。馬単と 3連単は着順どおりの並び、ほかは並びを問わない。"""

    wins: pd.DataFrame
    exactas: pd.DataFrame
    trifectas: pd.DataFrame
    quinellas: pd.DataFrame
    wides: pd.DataFrame
    trios: pd.DataFrame

    @classmethod
    def load(cls, con: duckdb.DuckDBPyConnection, day_from: str, day_to: str) -> LatePayouts:
        """``day_from``〜``day_to``（YYYYMMDD。両端を含む）の払戻を、地方の元DB から読む。"""
        return cls(WinPayoutRepository(con).load(day_from, day_to), ExactaPayoutRepository(con).load(day_from, day_to),
                   TrifectaPayoutRepository(con).load(day_from, day_to), QuinellaPayoutRepository(con).load(day_from, day_to),
                   WidePayoutRepository(con).load(day_from, day_to), TrioPayoutRepository(con).load(day_from, day_to))
