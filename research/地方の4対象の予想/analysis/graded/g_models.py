"""専用の能力の予想の部品: レースの中の勝ち馬を当てる学習（softmax）。木（LightGBM）と、少ない材料の式（条件付きロジット）の2つ。"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import g_common as g

KIND_WEIGHT = {"交流重賞": 3.0, "中央の上級": 1.0, "中央の3勝": 0.6, "地方の重賞": 0.7, "条件の交流": 0.4}
PARAMS = {"learning_rate": 0.03, "num_leaves": 12, "min_data_in_leaf": 120, "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 20.0, "max_bin": 63, "verbose": -1, "num_threads": 1}          # 同時に動く計算が多いと、複数スレッドは互いを待って進まない
TREES = 300
SEEDS = (1, 2)
#: 式のほうの材料（少なくする。向きが説明できるものだけ）。
LOGIT = ["f_time_pre_c", "f_mkt_pre_c", "f_time_best5_c", "f_mkt_mean3_c", "f_mkt_last_c", "f_time_near_c", "f_top_top3_c", "f_jockey_beat", "f_jockey_rate_c", "f_trainer_beat", "f_early3_c", "f_carried_c",
         "f_jra", "f_local_perf", "f_small_perf", "f_interval_long", "f_age_old", "f_post", "f_graded_top3"]


def ready(table: pd.DataFrame) -> pd.DataFrame:
    """学べる行: 走った馬だけ。勝ち馬がちょうど1頭のレースだけ。レースの順に並べ、レースの番号を付ける。"""
    part = table[table["ran"]].copy()
    part = part[part.groupby("race_id")["won"].transform("sum") == 1].sort_values(["race_date", "race_id", "horse_no"])
    part["code"] = pd.factorize(part["race_id"])[0]
    return part


def fit_trees(train: pd.DataFrame, features: list[str], seed: int, trees: int = TREES, half_life: float = 5.0) -> lgb.Booster:
    codes, label = train["code"].to_numpy(), train["won"].to_numpy(float)
    newest = pd.to_datetime(train["race_date"]).max()
    age = (newest - pd.to_datetime(train["race_date"])).dt.days.to_numpy() / 365.0
    weight = train["kind"].map(KIND_WEIGHT).to_numpy() * 0.5 ** (age / half_life)

    def objective(score: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = g.softmax_by(score, codes)
        return weight * (p - label), weight * np.maximum(p * (1 - p), 1e-6)

    data = lgb.Dataset(train[features], label=label, free_raw_data=True)
    return lgb.train({**PARAMS, "objective": objective, "seed": seed}, data, num_boost_round=trees)


def logit_frame(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out["f_interval_long"] = (table["f_interval"] > 150).astype(float)
    out["f_age_old"] = (table["f_age"] >= 8).astype(float)
    return out


def standard(train: pd.DataFrame, names: list[str]) -> tuple[pd.Series, pd.Series]:
    return train[names].mean(), train[names].std().replace(0, 1).fillna(1)


def design(table: pd.DataFrame, names: list[str], center: pd.Series, scale: pd.Series) -> np.ndarray:
    return ((table[names] - center) / scale).fillna(0.0).clip(-4, 4).to_numpy(float)


def fit_logit(x: np.ndarray, codes: np.ndarray, label: np.ndarray, weight: np.ndarray, l2: float, start: np.ndarray | None = None) -> np.ndarray:
    """重みつきの条件付きロジット。``l2`` は ``start``（省けば 0）へ引き戻す強さ。"""
    prior = np.zeros(x.shape[1]) if start is None else start

    def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
        p = g.softmax_by(x @ beta, codes)
        value = -np.sum(weight * label * np.log(np.clip(p, 1e-12, None))) + 0.5 * l2 * np.sum((beta - prior) ** 2)
        return value, x.T @ (weight * (p - label)) + l2 * (beta - prior)

    return minimize(loss, prior.copy(), jac=True, method="L-BFGS-B").x


def score_line(table: pd.DataFrame, column: str) -> tuple[float, float, float]:
    """勝ち馬の対数尤度の平均・いちばん上の馬の勝率・いちばん上の馬の3着以内率（走った馬の中で）。"""
    part = table[table["ran"]].copy()
    total = part.groupby("race_id")[column].transform("sum")
    part["p"] = part[column] / total
    winners = part[part["won"] == 1].drop_duplicates("race_id")
    top = part.sort_values(column, ascending=False).drop_duplicates("race_id")
    return float(np.log(winners["p"].clip(1e-9)).mean()), float(top["won"].mean()), float((top["finish"] <= 3).mean())
