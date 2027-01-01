"""着順の段（1着・2着・3着）ごとに、その段で選ばれる馬を当てる問題の行を作る。"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: 段の名前 → その段で決まる着順。
STAGES = {"1着": 1, "2着": 2, "3着": 3}


def stage_frame(frame: pd.DataFrame, place: int) -> pd.DataFrame:
    """``place`` 着を当てる段の行。それより上の着順の馬を除いた残りの馬が並び、``won`` はその着順の馬だけ True。

    1〜3着がちょうど1頭ずつ決まったレースだけを使う（同着のレースは除く）。行はレース・馬番の順のまま。
    """
    rank = frame["rank"].to_numpy(dtype=float)
    counts = pd.DataFrame({"race_id": frame["race_id"].to_numpy(), "first": rank == 1, "second": rank == 2, "third": rank == 3}).groupby("race_id", sort=False).sum()
    clean = counts.index[(counts["first"] == 1) & (counts["second"] == 1) & (counts["third"] == 1)]
    keep = frame["race_id"].isin(clean).to_numpy() & ~(rank < place)
    part = frame[keep].copy()
    part["won"] = part["rank"].to_numpy(dtype=float) == place
    return part.reset_index(drop=True)


def winner_gain(part: pd.DataFrame, probability: np.ndarray, baseline: np.ndarray) -> pd.DataFrame:
    """レースごとの、選ばれた馬の対数の確率の、基準との差。列: race_id・date・gain。確率が NaN のレースは入れない。"""
    won = part["won"].to_numpy()
    known = np.isfinite(probability) & np.isfinite(baseline)
    gain = np.log(np.maximum(probability[won & known], 1e-12)) - np.log(np.maximum(baseline[won & known], 1e-12))
    return pd.DataFrame({"race_id": part["race_id"].to_numpy()[won & known], "date": part["date"].to_numpy()[won & known], "gain": gain})
