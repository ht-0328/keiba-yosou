"""読み違いのモデルの点数の両端で、実際の結果が「点数から見た数」より極端でないかを見る（未来の情報の漏れの見張り）。

正直なモデルは、点数の端では控えめに外れる（実際の結果は、点数が言うより市場の見込みに近い）。結果を知っているモデルは逆で、
点数が低い端の馬が点数の言う以上に来ず、高い端の馬が点数の言う以上に来る。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson

#: 端に入れる馬の割合と、「要確認」とする確率の線（年ごと・列ごと・両端で見るので、小さくしてある）。
SHARE, LINE = 0.01, 0.0001


def tail_checks(score: np.ndarray, actual: np.ndarray, start: np.ndarray, groups: np.ndarray, share: float = SHARE) -> pd.DataFrame:
    """``groups``（年など）ごと・両端ごとの表。

    ``score`` は出発点の logit に足す点数、``actual`` は当たり（真偽）、``start`` は出発点の確率（市場から見た確率）。
    列: 組・端・馬・点数の平均・出発点の見込みの数・点数から見た数・実際の数・点数より極端な確率（ポアソン）・要確認。
    """
    frame = pd.DataFrame({"score": score, "actual": np.asarray(actual, dtype=float), "start": start, "group": groups})
    frame = frame[np.isfinite(frame["score"]) & np.isfinite(frame["start"])]
    odds = frame["start"] / (1.0 - frame["start"]) * np.exp(frame["score"])
    frame["implied"] = odds / (1.0 + odds)
    rows = []
    for group, part in frame.groupby("group"):
        for side, tail in (("低い", part["score"] <= part["score"].quantile(share)), ("高い", part["score"] >= part["score"].quantile(1.0 - share))):
            implied, seen = float(part.loc[tail, "implied"].sum()), int(part.loc[tail, "actual"].sum())
            chance = float(poisson.cdf(seen, implied) if side == "低い" else poisson.sf(seen - 1, implied))
            rows.append({"組": group, "端": side, "馬": int(tail.sum()), "点数の平均": round(float(part.loc[tail, "score"].mean()), 3),
                         "出発点の見込みの数": round(float(part.loc[tail, "start"].sum()), 1), "点数から見た数": round(implied, 1), "実際の数": seen,
                         "点数より極端な確率": chance, "要確認": chance < LINE})
    return pd.DataFrame(rows)
