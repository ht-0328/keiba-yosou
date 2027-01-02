"""今回の調教を、その馬が過去に好走したときの調教・いつもの調教・前走の調教と比べた材料を作る。使うのは、その走より前の走の調教と着順だけ。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .material_parts import sum_before

#: 比べる調教の列（学習用の表の列。時計は小さいほど速い）。
METRICS = ("坂路_4F最速14日", "坂路_1F最速14日", "坂路_直前4F", "坂路_直前1F", "ウッド_5F最速30日", "ウッド_1F最速30日", "坂路_本数14日", "ウッド_本数30日")
_KINDS = ("好走時との差", "いつもとの差", "前走との差")
COLUMNS = tuple(f"{metric}_{kind}" for metric in METRICS for kind in _KINDS) + ("調教のある好走の数",)


def training_materials(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` は、発走時刻の順に並んだ馬の走の表（``horse_id``・``finish``（無ければ NaN）と ``METRICS`` の列）。返す表は同じ行の並びで、列は ``COLUMNS``。

    好走 = 3着以内。その走より前の走だけを振り返るので、その走の着順は使わない。
    """
    horse = table["horse_id"]
    good = (table["finish"].astype(float) <= 3).to_numpy()
    out = pd.DataFrame(index=table.index)
    for metric in METRICS:
        now = table[metric].astype(float)
        out[f"{metric}_好走時との差"] = now - _before_mean(now, horse, good)
        out[f"{metric}_いつもとの差"] = now - _before_mean(now, horse, np.ones(len(table), dtype=bool))
        out[f"{metric}_前走との差"] = now - now.groupby(horse, sort=False).shift(1)
    counted = pd.Series((good & table[METRICS[0]].notna().to_numpy()).astype(float), index=table.index)
    out["調教のある好走の数"] = sum_before(counted, horse)
    return out[list(COLUMNS)]


def _before_mean(values: pd.Series, horse: pd.Series, mask: np.ndarray) -> pd.Series:
    """同じ馬の、その走より前の走のうち ``mask`` の走の値の平均（1走も無ければ NaN）。"""
    used = mask & values.notna().to_numpy()
    total = pd.Series(np.where(used, values.to_numpy(dtype=float, na_value=0.0), 0.0), index=values.index)
    count = pd.Series(used.astype(float), index=values.index)
    total_before, count_before = sum_before(total, horse), sum_before(count, horse)
    return total_before / count_before.where(count_before > 0)
