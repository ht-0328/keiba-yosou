"""買った馬（軸と相手）に、単勝・馬単・3連単・ワイド・馬連・3連複の払戻を当てて、1頭1行の成績の表にする。"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .late_payouts import LatePayouts
from .late_pick import LatePick

#: 成績の表の列。金額は 1点 100円で買ったときの円。
COLUMNS: tuple[str, ...] = ("race_id", "day", "horse_no", "win_cost", "win_back", "exacta_cost", "exacta_back", "trifecta_cost", "trifecta_back",
                            "wide_cost", "wide_back", "quinella_cost", "quinella_back", "trio_cost", "trio_back")
STAKE = 100


class LateSettlement:
    """``payouts`` は券種ごとの払戻（``LatePayouts``）。単勝の払戻の表に無いレース（まだ結果が無い・中止）の馬は、``settle`` の表に入れない。"""

    def __init__(self, payouts: LatePayouts) -> None:
        self._wins = {(str(row.race_id), int(row.horse_no)): float(row.payout) for row in payouts.wins.itertuples()}
        self._exactas = {(str(row.race_id), int(row.first), int(row.second)): float(row.payout) for row in payouts.exactas.itertuples()}
        self._trifectas = {(str(row.race_id), int(row.first), int(row.second), int(row.third)): float(row.payout)
                           for row in payouts.trifectas.itertuples()}
        self._quinellas = {(str(row.race_id), *sorted((int(row.first), int(row.second)))): float(row.payout) for row in payouts.quinellas.itertuples()}
        self._wides = {(str(row.race_id), *sorted((int(row.first), int(row.second)))): float(row.payout) for row in payouts.wides.itertuples()}
        self._trios = {(str(row.race_id), *sorted((int(row.first), int(row.second), int(row.third)))): float(row.payout)
                       for row in payouts.trios.itertuples()}
        self._settled = {str(race_id) for race_id in payouts.wins["race_id"]}

    def settle(self, picks: Iterable[tuple[str, LatePick]]) -> pd.DataFrame:
        """``picks`` は（レースID, 買った馬）の並び。開催日はレースID の頭 8 桁から。"""
        rows = [self._row(rid, pick) for rid, pick in picks if rid in self._settled]
        return pd.DataFrame(rows, columns=list(COLUMNS))

    def _row(self, rid: str, pick: LatePick) -> tuple:
        day = pd.Timestamp(f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}")
        exactas, trifectas, duos, trios = pick.exactas(), pick.trifectas(), pick.duos(), pick.trios()
        return (rid, day, pick.horse_no, STAKE, self._wins.get((rid, pick.horse_no), 0.0),
                STAKE * len(exactas), self._back(self._exactas, rid, exactas), STAKE * len(trifectas), self._back(self._trifectas, rid, trifectas),
                STAKE * len(duos), self._back(self._wides, rid, duos), STAKE * len(duos), self._back(self._quinellas, rid, duos),
                STAKE * len(trios), self._back(self._trios, rid, trios))

    @staticmethod
    def _back(payouts: dict[tuple, float], rid: str, combos: list[tuple]) -> float:
        """買った組の払戻の合計（外れの組は 0）。"""
        return sum(payouts.get((rid, *combo), 0.0) for combo in combos)
