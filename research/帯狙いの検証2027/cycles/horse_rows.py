"""``DecisionSet`` から、馬の単位の表（1行 = 1頭。レースの順）を作る。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .decision_set import DecisionSet


def horse_rows(decision: DecisionSet) -> pd.DataFrame:
    """列: race（レースの番号）・date・no・won（1着か）・placed（3着以内か）と、馬ごとの発走前の値（``DecisionSet.horse`` の名前のまま）、
    ``q_final``・``q10``（確定・発走前の単勝オッズの逆数をレースで合計 1 にそろえた値）。確定の単勝オッズの無い馬（取消など）は入れない。
    """
    combos = decision.combos
    known = np.isfinite(decision.horse["win_final"]) & np.isfinite(decision.horse["win10"]) & (decision.horse["win_final"] > 0)
    race, no = np.nonzero(known)
    frame = pd.DataFrame({"race": race, "date": combos.dates[race], "no": no, **{name: table[race, no] for name, table in decision.horse.items()}})
    hit = np.flatnonzero(combos.payout > 0)
    hit_race = combos.race_of_row()[hit]
    first = pd.MultiIndex.from_arrays([hit_race, combos.h[hit, 0].astype(np.int64)])
    top3 = pd.MultiIndex.from_arrays([np.repeat(hit_race, 3), combos.h[hit].astype(np.int64).ravel()])
    key = pd.MultiIndex.from_arrays([race, no])
    frame["won"], frame["placed"] = key.isin(first), key.isin(top3)
    for name, column in (("q_final", "win_final"), ("q10", "win10")):
        inverse = 1.0 / frame[column]
        frame[name] = inverse / inverse.groupby(frame["race"]).transform("sum")
    return frame
