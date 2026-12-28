"""「1着になる馬」「残りの中で2着になる馬」「残りの中で3着になる馬」を、市場の確率を出発点にして当てる学習。

- 点数 = λ（着順ごと）× 市場の確率の対数 ＋ 木が足す分。レースの中の softmax で確率にする。木が学ぶのは市場からのずれだけ。
- 1着の木と、2・3着の木を分ける（勝ち切る馬と、2・3着に来る馬の違いを持てる）。
- 1着の段は市場をそのまま信じる（λ=1）。2着・3着の λ は、学ぶ側のレースの対数尤度がいちばん良い値。
"""

from __future__ import annotations

from dataclasses import dataclass

import a21_softmax
import here
import lightgbm as lgb
import numpy as np
import pandas as pd

PARAMS = {"learning_rate": 0.03, "num_leaves": 12, "min_data_in_leaf": 150, "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 20.0,
          "max_bin": 63, "verbose": -1, "num_threads": here.THREADS}
POWERS = np.arange(0.5, 1.31, 0.05)


def stage_rows(table: pd.DataFrame, stage: int) -> pd.DataFrame:
    """``stage`` 着を当てる段の行: その着順がちょうど1頭のレースの、それより前の着順の馬を除いた馬。"""
    rows = table[~(table["finish"] < stage)].copy()
    rows["label"] = (rows["finish"] == stage).astype(float)
    good = rows.groupby("race_id")["label"].transform("sum") == 1
    earlier = table[table["finish"] < stage].groupby("race_id").size() if stage > 1 else None
    if earlier is not None:
        good &= rows["race_id"].map(earlier).fillna(0).to_numpy() == stage - 1
    return rows[good].sort_values(["race_date", "race_id", "horse_no"]).assign(stage=stage)


def best_power(rows: pd.DataFrame) -> float:
    starts, lm, won = a21_softmax.race_starts(rows["race_id"]), rows["lm"].to_numpy(), rows["label"].to_numpy() == 1
    return float(max(POWERS, key=lambda power: np.log(np.clip(a21_softmax.group_softmax(power * lm, starts)[won], 1e-9, None)).sum()))


def _boost(rows: pd.DataFrame, features: list[str], trees: int, seed: int, weight: np.ndarray, params: dict) -> lgb.Booster:
    offset, label = rows["offset"].to_numpy(), rows["label"].to_numpy()
    codes = rows["race_id"].astype(str) + "-" + rows["stage"].astype(str)
    starts = a21_softmax.race_starts(codes)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = a21_softmax.group_softmax(preds + offset, starts)
        return (p - label) * weight, np.maximum(p * (1.0 - p), 1e-6) * weight

    return lgb.train({**PARAMS, **params, "seed": seed, "objective": objective}, lgb.Dataset(rows[features].astype("float32"), label), num_boost_round=trees)


@dataclass
class StageModel:
    features: list[str]
    first: list[lgb.Booster]
    later: list[lgb.Booster]
    powers: tuple[float, float, float]
    shrink: float = 1.0

    @classmethod
    def fit(cls, table: pd.DataFrame, features: list[str], trees: tuple[int, int], seeds: range = range(3), final_weight: float = 1.0, params: dict | None = None) -> "StageModel":
        """``table`` は結果の出ているレースの行（market.market_columns を通したもの）。``final_weight`` はファイナルの行の重み。"""
        stages = [stage_rows(table, stage) for stage in (1, 2, 3)]
        powers = (1.0, best_power(stages[1]), best_power(stages[2]))
        for rows, power in zip(stages, powers):
            rows["offset"] = power * rows["lm"]
        later = pd.concat(stages[1:], ignore_index=True)
        weight = [np.where(rows["is_target"], final_weight, 1.0) for rows in (stages[0], later)]
        first = [_boost(stages[0], features, trees[0], seed, weight[0], params or {}) for seed in seeds] if trees[0] else []
        second = [_boost(later, features, trees[1], seed, weight[1], params or {}) for seed in seeds] if trees[1] else []
        return cls(features, first, second, powers)

    def scores(self, table: pd.DataFrame) -> pd.DataFrame:
        """馬ごとの点数（s1・s2・s3）。市場からのずれは ``shrink`` 倍する。"""
        data = table[self.features].astype("float32")
        gap = [np.mean([model.predict(data, raw_score=True) for model in models], axis=0) * self.shrink if models else np.zeros(len(table)) for models in (self.first, self.later)]
        lm = table["lm"].to_numpy()
        return pd.DataFrame({"race_id": table["race_id"].to_numpy(), "horse_no": table["horse_no"].to_numpy(), "s1": self.powers[0] * lm + gap[0],
                             "s2": self.powers[1] * lm + gap[1], "s3": self.powers[2] * lm + gap[1]})


def order_from_scores(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
    """1レースの点数から、1着 i・2着 j・3着 k の確率の表（合計 1）。"""
    count = len(s1)
    w1, w2, w3 = (np.exp(s - s.max()) for s in (s1, s2, s3))
    off = ~np.eye(count, dtype=bool)
    second = np.where(off, w2[None, :], 0.0)
    second /= second.sum(axis=1, keepdims=True)
    distinct = off[:, :, None] & off[:, None, :] & off[None, :, :]
    third = np.where(distinct, w3[None, None, :], 0.0)
    third /= np.clip(third.sum(axis=2, keepdims=True), 1e-12, None)
    return (w1 / w1.sum())[:, None, None] * second[:, :, None] * third


def log_likelihood(table: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """レースごとの、実際の1着・2着・3着に付けた確率の対数（ll1・ll2・ll3）。同着や、着順のそろわないレースは出さない。"""
    merged = table[["race_id", "race_date", "horse_no", "finish"]].merge(scores, on=["race_id", "horse_no"])
    rows = []
    for race, part in merged.groupby("race_id", sort=False):
        found = {"race_id": race, "race_date": part["race_date"].iloc[0]}
        for stage in (1, 2, 3):
            left = part[~(part["finish"] < stage)]
            hit = (left["finish"] == stage).to_numpy()
            score = left[f"s{stage}"].to_numpy()
            found[f"ll{stage}"] = float(score[hit][0] - np.logaddexp.reduce(score)) if hit.sum() == 1 else np.nan
        rows.append(found)
    return pd.DataFrame(rows)
