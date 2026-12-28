"""今の本番の方式の買い目（tools/高知ファイナルの買い目 の FinalRule をそのまま使う）。1点 100 円。

本番は「1300〜1600m・9頭以上」に合わないレースと、オッズの断面が無いレースでは買い目を出さない。それも同じにする。
"""

from __future__ import annotations

import here
import market
import pandas as pd

from 高知ファイナルの買い目.final_columns import MAX_DISTANCE, MIN_DISTANCE, MIN_FIELD
from 高知ファイナルの買い目.final_rule import FinalRule

STAKE = 100


def bets(minutes: int, everywhere: bool = False) -> pd.DataFrame:
    """精算に渡す買い目の表。``everywhere`` は、範囲の外のレースにも同じモデルを当てる（買い目を必ず出すとしたらの参考）。"""
    scored = pd.read_parquet(here.DATA / f"current-K{minutes}.parquet")
    scored = scored[scored["source"] == market.LIVE]
    if not everywhere:
        scored = scored[scored["distance_m"].between(MIN_DISTANCE, MAX_DISTANCE) & (scored["field_size"] >= MIN_FIELD)]
    rule, rows = FinalRule(), []
    for race, part in scored.groupby("race_id", sort=True):
        for ticket, combos in rule.decide(part).tickets.items():
            rows += [(race, ticket, *combo, *(0,) * (3 - len(combo)), STAKE) for combo in combos]
    return pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "stake"])
