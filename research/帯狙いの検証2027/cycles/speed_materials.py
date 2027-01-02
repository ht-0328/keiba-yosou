"""過去の走のスピード指数から、近走の時計の力・出走馬どうしの比べ・過去に走ったレースの水準の材料を作る。使うのは、その走より前の走の指数だけ。

スピード指数そのもの（1回の走の速さ）は、本体の部品（``共通.ability``）が作る。基準タイムやペースの補正は、渡した日までのレースだけで当てはめた版を使う
（当てる年ごとに、前の年の終わりまでで当てはめ直す。全部の期間で当てはめた版は、あとのレースの結果を含むので使わない）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .material_parts import sum_before

COLUMNS = ("時計_前走", "時計_近3走の平均", "時計_近5走の最高", "時計_同じ芝ダの近5走の最高", "時計_伸び", "時計_走数", "時計_近5走の最高_順位", "時計_近5走の最高_最良との差",
           "時計_近5走の最高_偏差", "時計_近3走の平均_順位", "時計_近3走の平均_最良との差", "時計_近3走の平均_偏差", "相手の時計の平均", "前走のレースの水準",
           "近5走のレースの水準", "今日の相手と前走の水準の差")
_TOP = 3


def speed_materials(runs: pd.DataFrame, figure: np.ndarray) -> pd.DataFrame:
    """``runs`` は ``material_runs.prepared`` の形、``figure`` は行ごとのその走のスピード指数（結果の無い走は NaN）。返す表は同じ行の並びで、列は ``COLUMNS``。"""
    frame = runs[["race_id", "horse_id", "surface"]].copy()
    frame["figure"] = figure
    finish = runs["finish"].to_numpy(dtype=float, na_value=np.nan)
    level = frame["figure"].where(finish <= _TOP).groupby(frame["race_id"], sort=False).transform("mean")
    horse = frame["horse_id"]
    before = frame["figure"].groupby(horse, sort=False).shift(1)
    out = pd.DataFrame(index=frame.index)
    out["時計_前走"] = before
    out["時計_近3走の平均"] = _rolled(before, horse, 3, "mean")
    out["時計_近5走の最高"] = _rolled(before, horse, 5, "max")
    same = [horse, frame["surface"]]
    out["時計_同じ芝ダの近5走の最高"] = _rolled(frame["figure"].groupby(same, sort=False).shift(1), same, 5, "max")
    out["時計_伸び"] = before - _rolled(frame["figure"].groupby(horse, sort=False).shift(2), horse, 3, "mean")
    known = frame["figure"].notna().astype(float)
    out["時計_走数"] = sum_before(known, horse)
    for name in ("時計_近5走の最高", "時計_近3走の平均"):
        grouped = out[name].groupby(frame["race_id"], sort=False)
        out[f"{name}_順位"] = grouped.rank(method="min", ascending=False)
        out[f"{name}_最良との差"] = out[name] - grouped.transform("max")
        out[f"{name}_偏差"] = (out[name] - grouped.transform("mean")) / grouped.transform("std").where(lambda spread: spread > 0)
    best = out["時計_近5走の最高"]
    grouped = best.groupby(frame["race_id"], sort=False)
    others = grouped.transform("count") - best.notna().astype(float)
    out["相手の時計の平均"] = (grouped.transform("sum") - best.fillna(0.0)) / others.where(others > 0)
    past_level = level.groupby(horse, sort=False).shift(1)
    out["前走のレースの水準"] = past_level
    out["近5走のレースの水準"] = _rolled(past_level, horse, 5, "mean")
    out["今日の相手と前走の水準の差"] = out["相手の時計の平均"] - past_level
    return out[list(COLUMNS)]


def _rolled(values: pd.Series, keys, runs: int, how: str) -> pd.Series:
    """``keys`` ごとの、直近 ``runs`` 個の平均か最大（もう1つ前にずらした値を渡す）。"""
    rolled = getattr(values.groupby(keys, sort=False).rolling(runs, min_periods=1), how)()
    levels = list(range(rolled.index.nlevels - 1))
    return rolled.reset_index(level=levels, drop=True).reindex(values.index)
