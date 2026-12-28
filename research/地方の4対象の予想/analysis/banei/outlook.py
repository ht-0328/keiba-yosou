"""これから何レースたまれば、何が言えるかを見積もる部品。

- 回収率 … 買ったレースを引き直して、その数のレースでどれだけ揺れるかを見る。実力を低く置くときは、当たりを同じ割合で間引く。
- 当たりの数 … 締め切りの市場が見込む数と比べる。払戻の高い低いに左右されないので、回収率より少ないレースで「力が残っているか」が分かる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson


def paybacks(races: pd.DataFrame, count: int, power: float | None = None, rounds: int = 5000, seed: int = 1228) -> np.ndarray:
    """``races``（bought.per_race の表）から ``count`` レースを引き直したときの回収率。``power`` は実力（回収率）で、省くと元の成績のまま。元より高い実力は置けない。"""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(races), (rounds, count))
    stake, paid = races["stake"].to_numpy()[pick], races["paid"].to_numpy()[pick]
    if power is not None:
        keep = power / (races["paid"].sum() / races["stake"].sum())
        if keep > 1:
            raise ValueError("元の成績より高い実力は置けません")
        paid = paid * (rng.random(pick.shape) < keep)
    return paid.sum(axis=1) / stake.sum(axis=1)


def seen_by_hits(expected: float, ratio: float, level: float = 0.05) -> float:
    """市場の見込みの当たりが ``expected`` 件のとき、本当の当たりやすさが市場の ``ratio`` 倍なら、「市場と同じではない」と言える割合（片側 ``level``）。"""
    line = poisson.isf(level, expected) + 1
    return float(poisson.sf(line - 1, expected * ratio))
