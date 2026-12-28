"""オッズを使わない予想の学び方（着順の段ごとに、残っている馬の中から1頭を当てる学習）。

- 能力: 1着の段と、2・3着の段を別々に学ぶ。市場は入れない。
- 世間の見立て: 確定の単勝の票の割合の対数を、同じ材料から当てる。
- 見落とし: 確定の単勝の票の割合を出発点にして、材料が足す分だけを学ぶ（1着の段・2・3着の段）。当てるときは、出発点を買う時刻の市場に差し替える。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

PARAMS = {"learning_rate": 0.04, "num_leaves": 15, "min_data_in_leaf": 150, "feature_fraction": 0.4, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "max_bin": 127,
          "verbose": -1, "num_threads": 4}
FIRST_DAY = "2017-01-01"              # 2016 年は過去の走の材料がそろわない


def starts_of(keys: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.append(True, keys[1:] != keys[:-1]))


def softmax(score: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """レース（同じ鍵が続く行）の中で合計 1 の確率。"""
    size = np.diff(np.append(starts, len(score)))
    value = np.exp(score - np.repeat(np.maximum.reduceat(score, starts), size))
    return value / np.repeat(np.add.reduceat(value, starts), size)


def stages(table: pd.DataFrame, places: tuple[int, ...]) -> pd.DataFrame:
    """段ごとの学習の行。その段の馬がちょうど1頭いるレースだけ（同着と、中止で着順の無い段を除く）。"""
    parts = []
    ran = table[~table["abnormal"].isin((1, 2, 3))]          # 走らなかった馬は、着順の候補に入れない
    for place in places:
        part = ran[ran["place"] >= place].copy()
        part["y"] = ((part["place"] == place) & (part["abnormal"] == 0)).astype(float)
        part["key"] = part["race_id"] + f"-{place}"
        parts.append(part[part.groupby("key")["y"].transform("sum") == 1])
    return pd.concat(parts, ignore_index=True)


def fit_order(table: pd.DataFrame, names: list[str], places: tuple[int, ...], trees: int, seed: int, offset: str | None = None, extra: dict | None = None) -> lgb.Booster:
    rows = stages(table if offset is None else table[table[offset].notna()], places)
    begins, label = starts_of(rows["key"].to_numpy()), rows["y"].to_numpy()
    shift = rows[offset].to_numpy(dtype=float) if offset else 0.0

    def objective(raw: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = softmax(raw + shift, begins)
        return p - label, np.maximum(p * (1 - p), 1e-6)

    return lgb.train({**PARAMS, **(extra or {}), "seed": seed, "objective": objective}, lgb.Dataset(rows[names], label), num_boost_round=trees)


def fit_crowd(table: pd.DataFrame, names: list[str], trees: int, seed: int) -> lgb.Booster:
    rows = table[table["log_share"].notna()]
    return lgb.train({**PARAMS, "num_leaves": 31, "seed": seed, "objective": "regression"}, lgb.Dataset(rows[names], rows["log_share"]), num_boost_round=trees)


def log_likelihood(table: pd.DataFrame, p: np.ndarray) -> float:
    won = (table["win"] == 1).to_numpy()
    return float(np.log(np.clip(p[won], 1e-6, None)).mean())
