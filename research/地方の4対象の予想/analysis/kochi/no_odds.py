"""オッズが無い・古いときの代わり: 材料だけから「売れ方の見込み」を作り、それを市場の代わりに入れて、同じ作りの予想をする。

- 売れ方の見込み: 高知の全レースの確定の売れ方（単勝の確率の対数。レースの中の平均との差）を、材料の足し算で当てる（ridge）。
- 予想: 市場の値を見込みに置き換えた表で、final_fit と同じ「移して直す」＋「ファイナルだけ」を学ぶ。
どちらも、学ぶのは当てる日の区切りより前のレースだけ。買う時刻のオッズは1つも使わない。
"""

from __future__ import annotations

import final_fit
import here  # noqa: F401
import linear_model
import numpy as np
import pandas as pd

RIDGE = 300.0
MATERIALS = [name for name in linear_model.columns(linear_model.USED) if name not in {f"z_{market}" for market in linear_model.MARKET}]


def _x(rows: pd.DataFrame, scale: np.ndarray) -> np.ndarray:
    return np.clip(rows[MATERIALS].to_numpy(dtype=float) / scale, -4, 4)


class Crowd:
    """売れ方の見込み。"""

    def __init__(self, learn: pd.DataFrame) -> None:
        self.scale = np.clip(learn[MATERIALS].std().to_numpy(), 1e-6, None)
        x, target = _x(learn, self.scale), (learn["lm"] - learn["lm"].groupby(learn["race_id"]).transform("mean")).to_numpy()
        self.beta = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ target)

    def put(self, rows: pd.DataFrame) -> pd.DataFrame:
        """市場の列（lm と、1番人気・大穴・ふつうの番組の材料）を、見込みに置き換えた表。"""
        out, race = rows.copy(), rows["race_id"]
        score = pd.Series(_x(rows, self.scale) @ self.beta, index=rows.index)
        out["lm"] = score - np.log(np.exp(score).groupby(race).transform("sum"))
        rank = out.groupby("race_id")["lm"].rank(method="first", ascending=False)
        for name, value in (("x_favorite", rank == 1), ("x_longshot", rank >= 10), ("x_plain_share", out["lm"] * race.isin(linear_model.plain_finals()))):
            value = value.astype(float)
            out[f"z_{name}"] = value - value.groupby(race).transform("mean")
        return out


def fit(learn: pd.DataFrame, end: str) -> tuple[Crowd, list[linear_model.LinearModel]]:
    """``end`` より前だけで学ぶ。``learn`` は final_fit.Data.learn（確定オッズの付いた高知の全レース）。"""
    past = learn[learn["race_date"] < end]
    crowd = Crowd(past)
    past, names = crowd.put(past), linear_model.columns(linear_model.USED)
    finals = past[past["is_target"]]
    prior = linear_model.LinearModel.fit(past, names, final_fit.PRIOR_RIDGE)
    own = linear_model.LinearModel(names, prior.scale, {stage: np.append(1.0, np.zeros(len(names))) for stage in (1, 2)})
    return crowd, [linear_model.LinearModel.fit(finals, names, ridge, start=start) for ridge, start in ((final_fit.MOVED_RIDGE, prior), (final_fit.OWN_RIDGE, own))]


def scores(crowd: Crowd, models: list[linear_model.LinearModel], rows: pd.DataFrame) -> pd.DataFrame:
    """（race_id・horse_no・s1・s2・s3・odds）。odds は売れ方の見込みから作った単勝オッズの代わりの値（表示には使わない）。"""
    replaced = crowd.put(rows)
    out = final_fit.scores(models, replaced)
    return out.merge(replaced.assign(odds=0.80 / np.exp(replaced["lm"]))[["race_id", "horse_no", "odds"]], on=["race_id", "horse_no"])
