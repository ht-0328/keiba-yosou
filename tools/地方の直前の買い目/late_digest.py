"""直前の買い目の成績（1頭1行の表）を、Discord に投稿する短い行にする（Discord は表を描けないので、券種ごとに1行）。"""

from __future__ import annotations

import pandas as pd

from .late_summary import TICKETS


class LateDigest:
    """``lines`` は 見出し（買った馬の数）と、券種ごとの1行（買った馬の数・的中・買った額 → 戻った額・回収率）。
    買った馬のいない券種の行は出さない。結果のある馬が1頭もいなければ、見出しに「買う馬なし」とだけ書く。"""

    def lines(self, label: str, settled: pd.DataFrame) -> list[str]:
        """``label`` は期間の名前（例 ``その日``）、``settled`` は ``LateSettlement.settle`` の表。"""
        if settled.empty:
            return [f"{label}: 買う馬なし"]
        rows = [self._line(ticket, settled[cost], settled[back]) for ticket, (cost, back) in TICKETS.items()]
        return [f"{label}（買った馬 {len(settled):,}頭）", *(row for row in rows if row)]

    @staticmethod
    def _line(ticket: str, cost: pd.Series, back: pd.Series) -> str:
        """その券種を買った馬（買った額のある行）だけで数える。買った馬がいなければ空。"""
        bought = cost > 0
        if not bought.any():
            return ""
        paid, returned = float(cost[bought].sum()), float(back[bought].sum())
        hits = int((back[bought] > 0).sum())
        return (f"・{ticket}: {int(bought.sum()):,}頭中 {hits:,}頭的中　{paid:,.0f}円 → {returned:,.0f}円"
                f"（回収率 {returned / paid:.1%}・収支 {returned - paid:+,.0f}円）")
