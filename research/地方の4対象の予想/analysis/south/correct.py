"""共通の先生（地方の全場で学んだもの）に、競馬場ごと・距離ごとの小さな補正を重ねる。

- 出発点は、確定オッズでの共通の先生の「ずれ」（前の研究の teacher-variants。その年より前だけで学んだもの）なので、補正が学ぶのは「見たことのない年での、共通の先生の外し方」。
- 年 Y の補正は、2022 年〜Y−1 年の南関東のレースで学ぶ（2023 年から当てられる）。材料は先生と同じ全部。木は小さく少なく（葉 7・60 本・学ぶ速さ 0.03）。
    python correct.py               # 確定オッズに当てた補正（上限の比べ用）と、モデルの保存
出力は south/data/models/fix-<くくり>-<値>-<年>.txt と south/data/raw/fix-<くくり>.parquet。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import a21_softmax
import a30_teacher_full as teacher
import common
import lightgbm as lgb
import teach

TREES, FIRST_YEAR = 60, 2022
PARAMS = dict(teacher.PARAMS, num_leaves=7, min_data_in_leaf=300, learning_rate=0.03, lambda_l2=50.0, num_threads=4)
DISTANCES = {"短": (0, 1300), "中": (1300, 1550), "長": (1550, 9999)}


def groups(table: pd.DataFrame, kind: str) -> pd.Series:
    """補正を分けるくくりの値（競馬場の名前か、距離の区分）。"""
    if kind == "場":
        return table["venue"]
    metres = table["f_distance_m"]
    return pd.Series(np.select([metres < high for _, high in DISTANCES.values()], list(DISTANCES), "長"), index=table.index)


def rows() -> tuple[pd.DataFrame, list[str]]:
    table, features = teacher.load()
    table = table[table["venue"].isin(setup.VENUES) & (table["year"] >= FIRST_YEAR)]
    raw = pd.concat([pd.read_parquet(common.DATA / f"teacher-variants-{year}.parquet") for year in range(FIRST_YEAR, 2027)])
    raw["base"] = raw[[f"s{seed}" for seed in range(1, 6)]].mean(axis=1)
    return table.merge(raw[["race_id", "horse_no", "base"]], on=["race_id", "horse_no"]).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True), features


def fit(train: pd.DataFrame, features: list[str]) -> lgb.Booster:
    offset = (train["m_log_prob"] + train["base"]).to_numpy(float)
    starts, label = a21_softmax.race_starts(train["race_id"]), train["won"].to_numpy(float)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = a21_softmax.group_softmax(preds + offset, starts)
        return p - label, np.maximum(p * (1.0 - p), 1e-6)

    return lgb.train(dict(PARAMS, objective=objective), lgb.Dataset(train[features], label), num_boost_round=TREES)


def main() -> None:
    common.lower_priority()
    table, features = rows()
    for kind in ("場", "距離"):
        group, out = groups(table, kind), []
        for year in range(FIRST_YEAR + 1, 2027):
            for value in sorted(group.unique()):
                model = fit(table[(table["year"] < year) & (group == value)], features)
                (teach.MODELS / f"fix-{kind}-{value}-{year}.txt").write_text(model.model_to_string(), encoding="utf-8", newline="\n")
                part = table[(table["year"] == year) & (group == value)]
                out.append(part[["race_id", "horse_no"]].assign(fix=model.predict(part[features], raw_score=True)))
            print(f"{kind} {year}", flush=True)
        pd.concat(out).to_parquet(teach.RAW / f"fix-{kind}.parquet", index=False)


if __name__ == "__main__":
    sys.exit(main())
