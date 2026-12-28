"""締め切りまでのオッズの動き（log(確定 ÷ 買う時刻)）を、南関東の行だけで、買う時刻ごとに学ぶ。

- drift_all: 全部の馬の平均の動き（締め切りの見立てのオッズ = 買う時刻のオッズ × exp(drift_all) を作るのに使う）
- drift_win: 勝ったときの動き（払戻の見込みに使う。勝つ馬ほど締め切りまでに売れるため）
月 M のレースは、M の1日より前（2024 年1月〜）だけで学ぶ。材料は前の研究の2段目（a09 の full）と同じ。
木の本数は「2024 年1〜4月で学び5〜6月で確かめる」で時刻ごとに決め、学ぶ行が増えた分は平方根で増やす（作る期間の成績は見ない）。

    python moves.py 10 [8 12 …]
出力は south/data/moves-K<分>.parquet。
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import setup

import a09_stage2
import ahead
import common

PARAMS = {"objective": "huber", "alpha": 1.0, "metric": "l2", "learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 100, "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 20.0, "max_bin": 63, "verbose": -1, "num_threads": 4, "seed": 1}
PILOT = ("2024-05-01", "2024-07-01")


def load(offset: int, last: str = "") -> tuple[pd.DataFrame, list[str]]:
    deck = pd.read_parquet(setup.DATA / f"deck-K{offset}.parquet")
    if last:
        deck = pd.concat([deck[deck["race_date"] < ahead.span(last)[0]], pd.read_parquet(setup.DATA / f"deck-K{offset}{ahead.ending(last)}.parquet")], ignore_index=True)
    deck["venue_cat"] = deck["venue_cat"].astype("float32")
    return deck, a09_stage2.feature_sets(deck)["full"]


def learnable(deck: pd.DataFrame) -> pd.DataFrame:
    return deck[deck["ran"] & deck["known"] & deck["final_odds"].notna()]


def parts(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"drift_all": rows, "drift_win": rows[rows["won"] == 1]}


def fit(rows: pd.DataFrame, features: list[str], trees: int, check: pd.DataFrame | None = None) -> lgb.Booster:
    params = dict(PARAMS, min_data_in_leaf=max(20, min(100, len(rows) // 60)))
    label = rows["drift"].clip(-2.0, 2.0)
    if check is None:
        return lgb.train(params, lgb.Dataset(rows[features], label), num_boost_round=trees)
    return lgb.train(params, lgb.Dataset(rows[features], label), num_boost_round=trees, valid_sets=[lgb.Dataset(check[features], check["drift"].clip(-2.0, 2.0))],
                     callbacks=[lgb.early_stopping(60, verbose=False)])


def tree_plan(rows: pd.DataFrame, features: list[str]) -> dict[str, tuple[int, int]]:
    """目的ごとの（木の本数, そのとき学んだ行の数）。"""
    early, check = rows[rows["race_date"] < PILOT[0]], rows[(rows["race_date"] >= PILOT[0]) & (rows["race_date"] < PILOT[1])]
    out = {}
    for name, part in parts(early).items():
        out[name] = (max(30, int(fit(part, features, 1500, parts(check)[name]).best_iteration)), len(part))
    return out


def predict(offset: int, first: str, end: str, last: str = "") -> pd.DataFrame:
    deck, features = load(offset, last)
    rows = learnable(deck)
    plan = tree_plan(rows, features)
    part = deck[(deck["race_date"] >= first) & (deck["race_date"] < end)]
    out = part[["race_id", "horse_no"]].assign(drift_all=np.nan, drift_win=np.nan)
    months = part["race_date"].str[:7]
    for month in sorted(months.unique()):
        past = rows[rows["race_date"] < f"{month}-01"]
        for name, some in parts(past).items():
            trees, base_rows = plan[name]
            model = fit(some, features, max(30, int(round(trees * (len(some) / base_rows) ** 0.5))))
            out.loc[months == month, name] = model.predict(part.loc[months == month, features])
    print(f"K={offset}: 木 {plan}・{len(out):,} 頭", flush=True)
    return out


def main() -> None:
    common.lower_priority()
    for offset in [int(v) for v in sys.argv[1:]]:
        predict(offset, setup.PERIODS["作る"][0], setup.PERIODS["選ぶ"][1]).to_parquet(setup.DATA / f"moves-K{offset}.parquet", index=False)


if __name__ == "__main__":
    main()
