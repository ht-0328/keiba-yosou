"""馬ごとの点数（倍率の対数など）を、3連単の組の 1・2・3着に置いた馬にそろえて並べる。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.combo_year import ComboYear
from .combo_parts import take_races

_MAX_NO = 18


def attach_scores(combos: ComboYear, scores: pd.DataFrame, columns: list[str]) -> tuple[ComboYear, dict[str, np.ndarray]]:
    """点数が 1〜3着に置いた馬の全部でそろうレースだけの組の表と、列ごとの（行, 3）の点数。

    ``scores`` は馬ごとの表（race_id・no と ``columns``）。
    """
    race_of = pd.Series(np.arange(combos.race_count), index=combos.rids.astype(str))
    known = scores[scores["race_id"].isin(race_of.index)]
    at = race_of.reindex(known["race_id"]).to_numpy()
    tables = {}
    for name in columns:
        tables[name] = np.full((combos.race_count, _MAX_NO + 1), np.nan)
        tables[name][at, known["no"].to_numpy()] = known[name].to_numpy()
    rows_race, numbers = combos.race_of_row()[:, None], combos.h.astype(np.int64)
    complete = np.logical_and.reduceat(np.all([np.isfinite(table[rows_race, numbers]).all(axis=1) for table in tables.values()], axis=0), combos.starts[:-1])
    races = np.flatnonzero(complete)
    kept = take_races(combos, races)
    return kept, {name: table[races][kept.race_of_row()[:, None], kept.h.astype(np.int64)] for name, table in tables.items()}
