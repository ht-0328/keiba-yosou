"""勝つ確率の予想: 市場の確率を出発点に、材料が足す分（市場からのずれ）だけを、上のクラスのダートのレース全部で学ぶ。

- 学ぶ側はその年より前の確定オッズと着順。当てる側は、市場を買う時刻のオッズに差し替える（材料は同じ）。
- 木（浅い・種を変えた2本の平均）と、少ない材料の式の2つを作り、確率の幾何平均を使う。
- 年ごとのモデルは graded/data/model-<年>.pkl に残す（材料の表より古ければ作り直す。最後の評価・本番も同じものを使う）。
"""

from __future__ import annotations

import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

import g_blend as b
import g_common as g
import g_models as m

LINEAR = [name for name in m.LOGIT if name not in ("f_mkt_last_c", "f_mkt_mean3_c")] + ["log_m", "is_top", "m_local"]
SHALLOW = {**m.PARAMS, "num_leaves": 6, "min_data_in_leaf": 250, "learning_rate": 0.02, "lambda_l2": 60.0, "feature_fraction": 0.4}
ROUNDS, SEEDS, FROM = 150, (1, 2), "2013-01-01"


def with_market(table: pd.DataFrame, win: str = "final_win") -> pd.DataFrame:
    part = m.logit_frame(table[table[win] > 0]).copy()
    part["m"] = b.market(part[win], part["race_id"])
    part["log_m"] = np.log(part["m"])
    part["is_top"] = (part["m"] == part.groupby("race_id")["m"].transform("max")).astype(float)
    part["m_local"] = part["log_m"] * (1 - part["f_jra"])
    return part


def tree(train: pd.DataFrame, names: list[str], seed: int) -> lgb.Booster:
    codes, label, offset = train["code"].to_numpy(), train["won"].to_numpy(float), train["log_m"].to_numpy(float)
    weight = train["kind"].map(m.KIND_WEIGHT).to_numpy()

    def objective(score: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = g.softmax_by(offset + score, codes)
        return weight * (p - label), weight * np.maximum(p * (1 - p), 1e-6)

    return lgb.train({**SHALLOW, "objective": objective, "seed": seed}, lgb.Dataset(train[names], label=label), num_boost_round=ROUNDS)


def linear_x(table: pd.DataFrame, center: pd.Series, scale: pd.Series) -> np.ndarray:
    x = np.array(m.design(table, LINEAR, center, scale))          # 写しを取る（材料が全部 float64 の表では、書き込めない配列が返る）
    x[:, LINEAR.index("log_m")] = (table["log_m"] - center["log_m"]) / scale["log_m"]          # 市場だけは切り詰めない
    return x


def fit(features: pd.DataFrame, before: str) -> dict[str, object]:
    """``before`` より前のレースだけで学んだモデル。"""
    table = with_market(features[(features["race_date"] < before) & (features["race_date"] >= FROM)])
    train = m.ready(table)
    names = [name for name in table.columns if name.startswith("f_")] + ["log_m", "is_top"]
    center, scale = m.standard(train, LINEAR)
    start = np.zeros(len(LINEAR))
    start[LINEAR.index("log_m")] = scale["log_m"]          # 市場をそのまま信じる所から始める
    beta = m.fit_logit(linear_x(train, center, scale), train["code"].to_numpy(), train["won"].to_numpy(float), train["kind"].map(m.KIND_WEIGHT).to_numpy(), 60.0, start)
    return {"before": before, "names": names, "trees": [tree(train, names, seed).model_to_string() for seed in SEEDS], "center": center, "scale": scale, "beta": beta}


def model_of(year: int) -> dict[str, object]:
    path, source = g.DATA / f"model-{year}.pkl", g.DATA / "features.parquet"
    if g.stale(path, source):
        path.write_bytes(pickle.dumps(fit(pd.read_parquet(source), f"{year}-01-01")))
    return pickle.loads(path.read_bytes())


def apply(model: dict[str, object], rows: pd.DataFrame, win: str) -> pd.DataFrame:
    """``rows``（材料の列と、買う時刻の単勝 ``win``）に、市場の確率 m と、予想の勝つ確率 p を付ける。"""
    part = with_market(rows, win).sort_values(["race_id", "horse_no"]).reset_index(drop=True)
    codes = pd.factorize(part["race_id"])[0]
    raw = sum(lgb.Booster(model_str=text).predict(part[model["names"]], raw_score=True, num_threads=1) for text in model["trees"]) / len(model["trees"])
    one = g.softmax_by(part["log_m"].to_numpy() + raw, codes)
    two = g.softmax_by(linear_x(part, model["center"], model["scale"]) @ model["beta"], codes)
    part["p"] = g.softmax_by((np.log(one) + np.log(two)) / 2, codes)
    return part
