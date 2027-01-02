"""年ごとに学び直した倍率の表（``walk_forward_multipliers.py`` がとっておく）を読み、レースの単位の値を作る。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .race_day_table import complete_races
from .walk_forward_multipliers import FILE

_FLOOR = 1e-12


def scored_horses(cache: Path, columns: list[str]) -> pd.DataFrame:
    """``columns``（倍率の列）が全部の馬でそろい、勝ち馬が1頭のレースだけ。レース・馬番の順。``year`` の列を足す。"""
    frame = complete_races(pd.read_parquet(cache / FILE), ["q_final", *columns])
    frame["year"] = frame["date"].dt.year
    return frame


def race_table(frame: pd.DataFrame, probability: np.ndarray) -> pd.DataFrame:
    """レースごとの、見込みの上積み（Σ 確率 × log(確率 ÷ 市場)）と実際の上積み（勝ち馬の対数の確率の、市場との差）。

    ``probability`` が NaN の行のレースは入れない。列: race_id・date・year・見込み・実際。
    """
    market = frame["q_final"].to_numpy()
    known = np.isfinite(probability)
    ratio = np.log(np.maximum(probability[known], _FLOOR) / market[known])
    part = frame.loc[known, ["race_id", "date", "year", "won"]].assign(expected=probability[known] * ratio, actual=np.where(frame["won"].to_numpy()[known], ratio, 0.0))
    table = part.groupby("race_id", sort=False).agg(date=("date", "first"), year=("year", "first"), 見込み=("expected", "sum"), 実際=("actual", "sum"))
    return table.reset_index()
