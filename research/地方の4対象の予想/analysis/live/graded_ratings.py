"""交流重賞の能力の数字（graded/c02_ratings.py の pre_*・runs_*）を、これから走る馬に付ける。

c02_ratings.py は、中央と地方の全レースを日付の順にたどって、能力の数字を1走ずつ更新する（全体で数十秒かかる）。
発走前は、朝の準備が作った過去走の表（history-最後.parquet。前の日までの行に「そのレースの前までの能力」と「その日の走り」が残っている）から、
出走馬ごとに、いちばん新しいダートの走のあとの値を、同じ式で1回だけ進める。全体をたどり直したときと同じ値になる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import c02_ratings

SURFACE = "ダート"          # 交流重賞はダートだけ。能力の数字は、ダートと芝で別
KINDS = ("time", "mkt")     # 着差の能力と、市場の能力


def after(pre: np.ndarray, runs: np.ndarray, perf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1走のあとの（能力, 数えた走数）。c02_ratings.engine の、1レース分の更新と同じ式。

    ``perf``（その日の走り）が無い走は、数えない（能力も走数も、その走の前のまま）。
    """
    pre, runs, perf = (np.asarray(values, dtype=float) for values in (pre, runs, perf))
    step = np.maximum(c02_ratings.FLOOR_K, 1.0 / (runs + 1.3))
    moved = pre + step * np.clip(perf - pre, -c02_ratings.CAP_STEP, c02_ratings.CAP_STEP)
    counted = np.isfinite(perf)
    rating = np.where(counted, np.where(np.isfinite(pre), moved, perf), pre)
    return rating, runs + counted


def attach(history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """出馬表の行（``rows``）に pre_*・runs_* を付ける。``history`` は、そのレースの日より前の、能力の数字の付いた過去走（日付の順）。

    ダートを走ったことの無い馬は、能力が空・走数が 0（c02_ratings.engine の初めの値）。
    """
    dirt = history[(history["surface"] == SURFACE) & history["horse_id"].isin(set(rows["horse_id"]))]
    last = dirt.drop_duplicates("horse_id", keep="last").set_index("horse_id").reindex(rows["horse_id"])
    known = last["race_id"].notna().to_numpy()
    out = rows.copy()
    for kind in KINDS:
        rating, runs = after(last[f"pre_{kind}"].to_numpy(float), last[f"runs_{kind}"].to_numpy(float), last[f"perf_{kind}"].to_numpy(float))
        out[f"pre_{kind}"], out[f"runs_{kind}"] = np.where(known, rating, np.nan), np.where(known, runs, 0.0)
        out[f"perf_{kind}"], out[f"level_{kind}"] = np.nan, np.nan
    return out
