"""直前の買い目の成績（勝負のレース1つで1行の表）を、Discord に投稿する短い行にする（Discord は表を描けないので、券種ごとに1行）。"""

from __future__ import annotations

import pandas as pd

from .late_summary import TICKETS, TOTAL, LateSummary


class LateDigest:
    """``lines`` は 見出し（勝負のレースの数）と、券種ごとの1行（買ったレースの数・的中・買った額 → 戻った額・回収率）と、合計の1行。
    買っていない券種の行は出さない。結果のある勝負のレースが1つも無ければ、見出しに「勝負のレースなし」とだけ書く。"""

    def lines(self, label: str, settled: pd.DataFrame) -> list[str]:
        """``label`` は期間の名前（例 ``その日``）、``settled`` は ``LateSettlement.settle`` の表。"""
        if settled.empty:
            return [f"{label}: 勝負のレースなし"]
        rows = [self._line(ticket, settled[cost], settled[back]) for ticket, (cost, back) in TICKETS.items()]
        rows.append(self._line(TOTAL, *LateSummary.total(settled)))
        return [f"{label}（勝負のレース {len(settled):,}）", *(row for row in rows if row)]

    @staticmethod
    def _line(ticket: str, cost: pd.Series, back: pd.Series) -> str:
        """その券種を買ったレース（買った額のある行）だけで数える。無ければ空。"""
        bought = cost > 0
        if not bought.any():
            return ""
        paid, returned = float(cost[bought].sum()), float(back[bought].sum())
        hits = int((back[bought] > 0).sum())
        return (f"・{ticket}: {int(bought.sum()):,}レース中 {hits:,}レース的中　{paid:,.0f}円 → {returned:,.0f}円"
                f"（回収率 {returned / paid:.1%}・収支 {returned - paid:+,.0f}円）")
