"""「市場からのずれ」を確定オッズで学ぶモデル（先生）を、学ぶ行の選び方を変えて作り、保存する。

    python teach.py all 2024 1        # 地方の全場で学ぶ（前の研究の a32 と同じ）・2024 年のレースに使う（2019〜2023 年で学ぶ）・乱数の種 1
    python teach.py south 2024 1      # 南関東の4場だけで学ぶ
    python teach.py heavy 2024 1      # 全場で学ぶが、南関東の行の重みを 3 倍にする
    python teach.py alone 2024 1      # 競馬場ごとに、その場の行だけで学ぶ（4つのモデル。名前は alone浦和 など）

- 学ぶのは、その年より前の年（2019 年〜）だけ。最後の評価の期間は読まない（2026 年のモデルは 2025 年までで学ぶので、読まなくても作れる）。
- 出力: south/data/models/<形>-<年>-s<種>.txt と、その年の南関東のレースに確定オッズで当てた「ずれ」south/data/raw/<形>-<年>-s<種>.parquet（上限の比べ用）。
"""

from __future__ import annotations

import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import setup

import a21_softmax
import a30_teacher_full as teacher
import a36_teacher_variants as variants
import common

FORMS = ("all", "south", "heavy", "alone")
HEAVY = 3.0
MODELS, RAW = setup.DATA / "models", setup.DATA / "raw"


def fit(train: pd.DataFrame, features: list[str], trees: int, seed: int, weight: np.ndarray) -> lgb.Booster:
    """a36 の fit と同じ学び方に、行ごとの重みを付けられるようにしたもの。"""
    offset, starts, label = train["m_log_prob"].to_numpy(float), a21_softmax.race_starts(train["race_id"]), train["won"].to_numpy(float)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = a21_softmax.group_softmax(preds + offset, starts)
        return (p - label) * weight, np.maximum(p * (1.0 - p), 1e-6) * weight

    params = dict(teacher.PARAMS, seed=seed, num_threads=4, objective=objective)
    return lgb.train(params, lgb.Dataset(train[features], label), num_boost_round=trees)


def tree_count(rows: int, base_rows: int) -> int:
    return max(30, int(round(variants.BEST_TREES * (rows / base_rows) ** 0.5)))


def rows_for(table: pd.DataFrame, form: str, year: int) -> tuple[pd.DataFrame, np.ndarray]:
    train = table[table["year"] < year]
    south = train["venue"].isin(setup.VENUES).to_numpy()
    if form == "south":
        return train[south], np.ones(int(south.sum()))
    if form.startswith("alone"):
        own = (train["venue"] == form[len("alone"):]).to_numpy()
        return train[own], np.ones(int(own.sum()))
    return train, np.where(south, HEAVY, 1.0) if form == "heavy" else np.ones(len(train))


def main() -> None:
    common.lower_priority()
    forms = [f"alone{venue}" for venue in setup.VENUES] if sys.argv[1] == "alone" else [sys.argv[1]]
    years, seeds = [int(v) for v in sys.argv[2].split(",")], [int(v) for v in sys.argv[3].split(",")]
    MODELS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    table, features = teacher.load()
    (MODELS / "features.txt").write_text("\n".join(features), encoding="utf-8")
    base_rows = int((table["year"] <= variants.BASE_YEAR).sum())
    for form, year in [(form, year) for form in forms for year in years]:
        train, weight = rows_for(table, form, year)
        venues = [form[len("alone"):]] if form.startswith("alone") else setup.VENUES
        part = table[(table["year"] == year) & table["venue"].isin(venues)]
        for seed in seeds:
            name, started = f"{form}-{year}-s{seed}", time.perf_counter()
            if (RAW / f"{name}.parquet").exists():
                continue
            model = fit(train, features, tree_count(len(train), base_rows), seed, weight)
            (MODELS / f"{name}.txt").write_text(model.model_to_string(), encoding="utf-8", newline="\n")
            part[["race_id", "horse_no"]].assign(raw=model.predict(part[features], raw_score=True)).to_parquet(RAW / f"{name}.parquet", index=False)
            print(f"{name}: 学ぶ {len(train):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
