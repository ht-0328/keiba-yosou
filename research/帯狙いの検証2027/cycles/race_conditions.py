"""学習用の表から、オッズを使わないレースの条件（発走前に分かるもの）を、馬の行にそろえて作る。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .race_day_table import TABLE

#: 条件の名前（表の列の順）。値は、ふつうのレースで 0 前後・幅が 1 前後になるように置き直してある。
CONDITIONS = ("出走頭数", "クラス", "芝", "距離", "ハンデ戦", "2歳戦", "通算3走以下の馬の割合", "前走の指数が無い馬の割合")
_TOP_CLASS, _FEW_RUNS = 10.0, 3.0


def race_conditions(folder: Path, rows: np.ndarray, race_ids: np.ndarray) -> pd.DataFrame:
    """``rows``（学習用の表の行の番号）と同じ並びで、そのレースの条件を返す（同じレースの馬は同じ値）。"""
    source = pd.read_pickle(folder / TABLE / "features.pkl")[["出走頭数", "class_order", "芝ダ", "距離", "ハンデ戦", "馬齢", "通算の出走数", "指数_前走"]].iloc[rows]
    source = source.reset_index(drop=True)
    by_race = pd.Series(race_ids).to_numpy()
    grouped = source.assign(few=(source["通算の出走数"] <= _FEW_RUNS).astype(float), blank=source["指数_前走"].isna().astype(float)).groupby(by_race, sort=False)
    table = pd.DataFrame({
        "出走頭数": (grouped["出走頭数"].transform("first") - 14.0) / 4.0,
        "クラス": (grouped["class_order"].transform("first").clip(upper=_TOP_CLASS) - 3.0) / 2.0,
        "芝": (source["芝ダ"] == "芝").astype(float) - 0.5,
        "距離": (source["距離"] - 1600.0) / 400.0,
        "ハンデ戦": source["ハンデ戦"].astype(float),
        "2歳戦": (grouped["馬齢"].transform("max") <= 2.0).astype(float),
        "通算3走以下の馬の割合": (grouped["few"].transform("mean") - 0.35) / 0.3,
        "前走の指数が無い馬の割合": grouped["blank"].transform("mean"),
    })
    return table[list(CONDITIONS)]
