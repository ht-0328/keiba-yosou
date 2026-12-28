"""高知ファイナルの判断と材料（kochi/race_view.RaceView）を、通知の Material にする。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "kochi"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import race_view  # noqa: E402
from material import Material  # noqa: E402


def horses_of(view: race_view.RaceView, fallback: bool) -> pd.DataFrame:
    """馬ごとの値。代替のときの view の単勝は、材料から見込んだ売れ方なので、人気とオッズには使わない。"""
    size = len(view.numbers)
    return pd.DataFrame({"horse_no": view.numbers, "rank": np.full(size, np.nan) if fallback else view.rank.astype(float), "odds": np.full(size, np.nan) if fallback else view.win,
                         "p_win": view.p1, "p_top2": view.p1 + view.p2, "p_top3": view.top3})


def material(view: race_view.RaceView, made: decision.Decision, fallback: bool) -> Material:
    return Material(made, horses_of(view, fallback), view.sold)


def collect(period: str, no_odds: bool = False) -> list[Material]:
    """保存済みの予想から、期間の全レースの判断。``no_odds`` は、どのレースもオッズが届かなかったものとして、代替の買い目で作る。"""
    import backtest
    import k18_results
    import odds

    ids = set(odds.races(base.KOCHI_FINAL, period)["race_id"])
    board = k18_results.boards((base.MAIN_MINUTES,))[0 if no_odds else base.MAIN_MINUTES]
    return [material(view, made, fallback) for (view, fallback), made in zip(board.views, backtest.decided(board)) if view.race_id in ids]
