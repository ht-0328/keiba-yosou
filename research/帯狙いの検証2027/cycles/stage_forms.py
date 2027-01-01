"""着順の段（1着・2着・3着）ごとに、重ねる列の組（形）をいくつか並べて、レースごとの上積みを出す。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common_table import EXTRA_FIRST
from .forward_weights import forward_fit
from .stacked_score import FORWARD_YEARS
from .stage_rows import STAGES, stage_frame, winner_gain


def stage_form_gains(frame: pd.DataFrame, forms: dict[str, list[str]], stages: tuple[str, ...] = tuple(STAGES)) -> dict[str, pd.DataFrame]:
    """段の名前 → レースごとの表（列: race_id・date と、形の名前ごとの上積み）。``stages`` で段を選べる（段ごとに形を変えるとき用）。

    ``frame`` はレース・馬番の順の馬の表（``q_final``・``rank``・``year`` と形の列）。重みは当てる年より前の年だけで決める。
    上積みの基準は、その段で確定の単勝の対数に指数を当てはめたもの。重みを年ごとに決められる行（短い表から足した行より前）だけを使う。
    """
    old = frame[frame["date"].to_numpy() < EXTRA_FIRST].reset_index(drop=True)
    tables = {}
    for stage in stages:
        part = stage_frame(old, STAGES[stage])
        market, won, race_ids, years = np.log(part["q_final"].to_numpy()), part["won"].to_numpy(), part["race_id"].to_numpy(), part["year"].to_numpy()
        baseline = forward_fit(market[:, None], won, race_ids, years, FORWARD_YEARS).probability
        table = None
        for name, columns in forms.items():
            stacked = np.column_stack([market, part[columns].to_numpy()])
            gain = winner_gain(part, forward_fit(stacked, won, race_ids, years, FORWARD_YEARS).probability, baseline)
            table = gain[["race_id", "date"]].copy() if table is None else table
            table[name] = gain["gain"].to_numpy()
        tables[stage] = table
    return tables
