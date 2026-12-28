"""買い目を決める時刻の材料（発走前のオッズ＋能力の予想）から、着順の確率と、締め切りまでのオッズの動きを当てる。

    uv run python "research/地方の予想の作り直し/analysis/a09_stage2.py" 12 [種]     # 断面（発走の何分前）と乱数の種（省くと 12・1）

- 月 M のレースは、M の 1 日より前のレースだけで学んだモデルで当てる（2024-07 から。毎月学び直す形）。
- 木の本数は、作る期間の中（2024 年で学び 2025 年 1〜6 月で確かめる）で決めて、どの月にも使う（学ぶ行の数の平方根に合わせて増やす）。
- 当てるもの: 1着（won）・2着以内（top2）・3着以内（top3）・オッズの動き（drift = log(確定の単勝 ÷ そのときの単勝)）。
- 材料の組: mkt = 市場の材料とレースの条件だけ／abl = 能力の予想とレースの条件だけ／full = 全部。
出力は data/stage2-K<K>-s<種>.parquet（race_id・horse_no・<当てるもの>_<材料の組>）。

    uv run python "research/地方の予想の作り直し/analysis/a09_stage2.py" 12 --final 2026-12-27     # その日より前の全部で学んだモデルを保存する（並行記録用）
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

FIRST_MONTH = "2024-07"
PILOT_TRAIN_UNTIL, PILOT_VALID_UNTIL = "2025-01-01", "2025-07-01"
THREADS = int(os.environ.get("LOCAL_REBUILD_THREADS", "6"))          # 通知が止まっている夜は増やしてよい
#: 保存したモデルの置き場（並行記録が読む。この下に、学びの締め日ごとのフォルダ）。
MODELS = common.DATA / "models"
TARGETS = {"won": "binary", "top2": "binary", "top3": "binary", "drift": "regression"}
RACE_CONTEXT = ["venue_cat", "m_field", "f_distance_m", "f_class_order", "f_month", "f_race_no", "f_condition_no", "f_is_turf", "f_is_graded"]
PARAMS = {"learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
          "max_bin": 127, "verbose": -1, "num_threads": THREADS}


def feature_sets(deck: pd.DataFrame) -> dict[str, list[str]]:
    market = [name for name in deck.columns if name.startswith("m_") and name != "m_field"]
    ability = [name for name in deck.columns if name.startswith("a_")]
    horse = [name for name in deck.columns if name.startswith("f_") and name not in RACE_CONTEXT]
    return {"mkt": market + RACE_CONTEXT, "abl": [name for name in ability if name != "a_vs_market"] + horse + RACE_CONTEXT, "full": market + ability + horse + RACE_CONTEXT}


def fit(train: pd.DataFrame, features: list[str], target: str, trees: int, seed: int, valid: pd.DataFrame | None = None) -> lgb.Booster:
    params = dict(PARAMS, seed=seed)
    if TARGETS[target] == "binary":
        params.update(objective="binary", metric="binary_logloss")
    else:
        params.update(objective="huber", alpha=1.0, metric="l2")
    data = lgb.Dataset(train[features], train[target])
    sets = [lgb.Dataset(valid[features], valid[target])] if valid is not None else []
    callbacks = [lgb.early_stopping(60, verbose=False)] if valid is not None else []
    return lgb.train(params, data, num_boost_round=trees, valid_sets=sets, callbacks=callbacks)


def pilot_trees(usable: pd.DataFrame, sets: dict[str, list[str]], offset: int) -> dict[str, int]:
    """木の本数（材料の組×当てるもの）。作る期間の中だけで決めて、ファイルに残す。"""
    path = common.DATA / f"stage2-trees-K{offset}.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    train = usable[usable["race_date"] < PILOT_TRAIN_UNTIL]
    valid = usable[(usable["race_date"] >= PILOT_TRAIN_UNTIL) & (usable["race_date"] < PILOT_VALID_UNTIL)]
    for kind, features in sets.items():
        for target in TARGETS:
            name = f"{target}_{kind}"
            if name in saved:
                continue
            model = fit(train, features, target, 2000, 1, valid)
            saved[name] = int(model.best_iteration or model.current_iteration())
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    saved["_rows"] = len(train)
    return saved


def load(offset: int) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """買う時刻の表・材料の組・学べる行（出走して、確定オッズのある馬）。"""
    deck = pd.read_parquet(common.DATA / f"deck-K{offset}.parquet")
    deck["venue_cat"] = deck["venue_cat"].astype("float32")
    return deck, feature_sets(deck), deck[deck["ran"] & deck["known"] & deck["final_odds"].notna()]


def save_final(offset: int, seed: int, until: str) -> None:
    """``until`` より前のレース全部で学んだモデル（材料の組 full）を保存する。並行記録で、その日以後のレースに使う。"""
    deck, sets, usable = load(offset)
    trees = pilot_trees(usable, sets, offset)
    train = usable[usable["race_date"] < until]
    scale = (len(train) / trees["_rows"]) ** 0.5
    folder = MODELS / until
    folder.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        count = max(30, int(round(trees[f"{target}_full"] * scale)))
        model = fit(train, sets["full"], target, count, seed)
        (folder / f"stage2-K{offset}-{target}.txt").write_text(model.model_to_string(), encoding="utf-8")          # 置き場の名前が日本語なので、LightGBM に書かせない
        print(f"{target}: {until} より前の {len(train):,} 行・木 {count} 本で学んで保存", flush=True)
    (folder / f"stage2-K{offset}.json").write_text(json.dumps({"until": until, "rows": len(train), "seed": seed, "features": sets["full"]}, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")


def main() -> None:
    common.lower_priority()
    if "--final" in sys.argv:
        at = sys.argv.index("--final")
        save_final(int(sys.argv[1]) if sys.argv[1].isdigit() else 12, 1, sys.argv[at + 1])
        return
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    deck, sets, usable = load(offset)
    trees = pilot_trees(usable, sets, offset)
    print("木の本数:", trees, flush=True)
    # 乱数の種を変えた確かめは、材料の組を絞って流せる（例 LOCAL_REBUILD_KINDS=full）
    only = os.environ.get("LOCAL_REBUILD_KINDS")
    if only:
        sets = {kind: sets[kind] for kind in only.split(",")}
    # 3つ目の引数: 何か月ごとに学び直すか（省くと 1）。4つ目: 木の本数の上限（省くと無し）。速く回したいときに使う
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    cap = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6
    months = sorted(month for month in deck["race_date"].str[:7].unique() if month >= FIRST_MONTH)
    out = deck[["race_id", "horse_no"]].copy()
    for name in [f"{target}_{kind}" for kind in sets for target in TARGETS]:
        out[name] = np.nan
    started = time.perf_counter()
    month_of = deck["race_date"].str[:7]
    for at in range(0, len(months), step):
        block = months[at:at + step]
        train = usable[usable["race_date"] < f"{block[0]}-01"]
        test = month_of.isin(block)
        scale = (len(train) / trees["_rows"]) ** 0.5
        for kind, features in sets.items():
            for target in TARGETS:
                name = f"{target}_{kind}"
                model = fit(train, features, target, min(cap, max(30, int(round(trees[name] * scale)))), seed)
                out.loc[test, name] = model.predict(deck.loc[test, features])
        print(f"{block[0]}〜{block[-1]}: 学ぶ {len(train):,} 行・当てる {int(test.sum()):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    out = out[deck["race_date"].str[:7] >= FIRST_MONTH]
    out.to_parquet(common.DATA / f"stage2-K{offset}-s{seed}.parquet", index=False)


if __name__ == "__main__":
    main()
