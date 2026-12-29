"""オッズの動きの予想（s03_teacher.py）に渡す材料の列。どれも、買う時刻までに見えていたものだけから作る。"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: 割合の下限（対数を取るため）。
FLOOR = 1e-4
STRENGTHS = ("q_place", "q_bracket", "q_quinella")
EARLIER = ("m_3", "m_20", "m_30", "m_60")
ABILITIES = ("a_lgb_win", "a_lgb_rank", "a_lgb_top2", "a_lgb_top3")
NUMBERS = ("venue", "track", "going_dirt", "age_code", "sex")
#: 馬の表にあって、発走前の通知では作れない列（馬連の時系列は発走前に取っていない。能力の予想の lgb_rank は本番で作っていない）。
#: 通知に入れる選び方は、この列を空にして学び、空にして確かめる（s03_teacher.py の「通知の形」・live/aimed_kochi.py）。
NOT_LIVE = ("q_quinella", "pair_top2", "a_lgb_rank")
FEATURES = ["lm", "win", "rank", "runners", "top_m", "lm_top", "spread", "d_q_place", "d_q_bracket", "d_q_quinella", "d_top2", "mv_m_3", "mv_m_20", "mv_m_30", "mv_m_60",
            "place_low", "place_low_rel", "place_width", "s_a_lgb_win", "d_a_lgb_win", "d_a_lgb_rank", "d_a_lgb_top2", "d_a_lgb_top3", "a_rank",
            "venue", "distance", "race_no", "going_dirt", "age_code", "sex", "age", "frame", "horse_no", "month", "snap_age"]


def ratio(top: pd.Series, bottom: pd.Series) -> pd.Series:
    """2つの割合の比の対数。どちらかが無ければ空。"""
    return np.log(top.clip(lower=FLOOR) / bottom.clip(lower=FLOOR)).where(top.notna() & bottom.notna())


def prepared(table: pd.DataFrame) -> pd.DataFrame:
    """馬の表（s02_table.py）に ``FEATURES`` の列を足す。"""
    race = table.groupby("race_id")
    out = table.copy()
    out["runners"] = race["horse_no"].transform("size")
    out["lm"] = np.log(out["m"].clip(lower=FLOOR))
    out["rank"] = race["m"].rank(ascending=False, method="first")
    out["top_m"] = race["m"].transform("max")
    out["lm_top"] = out["lm"] - np.log(out["top_m"])
    out["spread"] = -(out["m"] * out["lm"]).groupby(out["race_id"]).transform("sum")
    for name in STRENGTHS:
        out[f"d_{name}"] = ratio(out[name], out["m"])
    out["d_top2"] = ratio(out["pair_top2"], out["m"])
    for name in EARLIER:
        out[f"mv_{name}"] = ratio(out["m"], out[name])
    out["place_low_rel"] = np.log(out["place_low"].clip(lower=1.0)) - np.log(out["win"].clip(lower=1.0))
    out["place_width"] = np.log(out["place_high"].clip(lower=1.0) / out["place_low"].clip(lower=1.0))
    for name in ABILITIES:
        total = out.groupby("race_id")[name].transform("sum")
        out[f"s_{name}"] = out[name] / total.where(total > 0)
        out[f"d_{name}"] = ratio(out[f"s_{name}"], out["m"])
    out["a_rank"] = race["a_lgb_win"].rank(ascending=False, method="first")
    out["month"] = out["date"].str[5:7].astype(int)
    for name in NUMBERS:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    return out
