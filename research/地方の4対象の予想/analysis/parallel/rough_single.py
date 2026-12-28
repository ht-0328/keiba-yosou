"""記録だけの候補: 荒れやすい交流重賞で、買う時刻の4・5番人気の単勝を1点 100 円ずつ買う。

下調べ（notice/n02_rough_graded.py）は、最後の評価の前の期間だけで見たもの。採ったわけではないので、成績は決めた方式と別に数える。
荒れやすさは、買う時刻の単勝の売れ方から見た「4番人気以下が勝つ見込み」（notice/roughness.py と同じ区切り）。
"""

from __future__ import annotations

import pandas as pd

import base
import decision

NAME = "荒れやすい交流重賞の4・5番人気の単勝"
RANKS = (4, 5)
STAKE = 100


def decide(race_id: str, horses: pd.DataFrame, line: float) -> decision.Decision:
    """``horses`` は買う時刻に売れている馬（horse_no・win）。``line`` は「荒れやすい」の下限。"""
    table = horses[horses["win"] > 0].assign(share=lambda part: 1 / part["win"])
    table["rank"] = table["win"].rank(method="first")
    chance = float(table.loc[table["rank"] >= RANKS[0], "share"].sum() / table["share"].sum()) if len(table) else 0.0
    if chance < line:
        return decision.Decision(race_id, base.GRADED, {}, [], decision.SKIP, "－", [f"荒れやすいレースではない（4番人気以下が勝つ見込み {chance:.0%}・線 {line:.0%}）"])
    picks = table[table["rank"].isin(RANKS)].sort_values("rank")
    marks = {int(number): mark for number, mark in zip(picks["horse_no"], ("◎", "○"))}
    return decision.Decision(race_id, base.GRADED, marks, [("単勝", number, 0, 0, STAKE) for number in marks], decision.NORMAL, "－", [f"荒れやすいレース（4番人気以下が勝つ見込み {chance:.0%}）の4・5番人気"])
