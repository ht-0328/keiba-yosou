"""市場の確率（単勝オッズの逆数の割合）と、専用の能力の予想を混ぜて、勝つ確率にする部品。

点数 = a × log(市場) ＋ b × log(専用の予想) ＋ c × 地方馬か ＋ d × 市場の1番人気か。a〜d は、その年より前の交流重賞（2018年〜）の確定オッズと着順だけで決める。
レースが少ないので、「市場をそのまま信じる」（a = 1・ほかは 0）へ引き戻しながら合わせる。当てるときは、市場だけを買う時刻のオッズに差し替える。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import g_common as g
import g_models as m

NAMES = ["log_m", "log_own", "local", "top"]
PRIOR = np.array([1.0, 0.0, 0.0, 0.0])
PULL = 6.0


def market(win: pd.Series, race: pd.Series) -> pd.Series:
    inverse = 1.0 / win
    return inverse / inverse.groupby(race).transform("sum")


def prepare(table: pd.DataFrame, win: str, own: str = "p_own") -> pd.DataFrame:
    """オッズのある馬だけにし、材料の列（NAMES）とレースの番号を付ける。``table`` は race_id・horse_no・``win``・``own``・is_jra を持つ。"""
    part = table[table[win] > 0].sort_values(["race_id", "horse_no"]).copy()
    part["m"] = market(part[win], part["race_id"])
    own_share = part[own] / part.groupby("race_id")[own].transform("sum")
    part["log_m"], part["log_own"] = np.log(part["m"]), np.log(own_share.clip(1e-6))
    part["local"] = (~part["is_jra"]).astype(float)
    part["top"] = (part["m"] == part.groupby("race_id")["m"].transform("max")).astype(float)
    part["code"] = pd.factorize(part["race_id"])[0]
    return part


def fit(past: pd.DataFrame, names: list[str] = NAMES, pull: float = PULL) -> np.ndarray:
    part = past[past["ran"]]
    part = part[part.groupby("race_id")["won"].transform("sum") == 1].copy()
    part["code"] = pd.factorize(part["race_id"])[0]
    prior = np.array([PRIOR[NAMES.index(name)] for name in names])
    return m.fit_logit(part[names].to_numpy(float), part["code"].to_numpy(), part["won"].to_numpy(float), np.ones(len(part)), pull, prior)


def apply(part: pd.DataFrame, beta: np.ndarray, names: list[str] = NAMES) -> np.ndarray:
    return g.softmax_by(part[names].to_numpy(float) @ beta, part["code"].to_numpy())


def walk(final_rows: pd.DataFrame, target_rows: pd.DataFrame, names: list[str] = NAMES, pull: float = PULL, first: int = 2020) -> tuple[pd.Series, dict[int, np.ndarray]]:
    """年ごとに、その年より前の ``final_rows`` で合わせて、``target_rows``（買う時刻のオッズの行）に当てる。"""
    out, betas = pd.Series(np.nan, index=target_rows.index), {}
    years = target_rows["race_date"].str[:4].astype(int)
    for year in sorted(years.unique()):
        if year < first:
            continue
        betas[year] = fit(final_rows[final_rows["race_date"] < f"{year}-01-01"], names, pull)
        part = target_rows[years == year].copy()
        part["code"] = pd.factorize(part["race_id"])[0]
        out.loc[part.index] = apply(part, betas[year], names)
    return out, betas
