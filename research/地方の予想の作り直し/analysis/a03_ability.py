"""オッズを使わない能力の予想（馬の力・適性・展開・人の材料だけ）を、年ごとに時間の順を守って作る。

    uv run python "research/地方の予想の作り直し/analysis/a03_ability.py" lgb_win lgb_top3      # 作る予想の種類を並べる（省くと全部）
    uv run --with xgboost python "research/地方の予想の作り直し/analysis/a03_ability.py" xgb_win
    uv run python "research/地方の予想の作り直し/analysis/a03_ability.py" lgb_win --final 2026-12-27     # その日より前の全部で学んだモデルを保存する（並行記録用）

- 年 Y のレースは、Y より前の年のレースだけで学んだモデルで当てる（2019〜2026 年の 8 回）。
- 木の本数は、2021 年までで学んで 2022 年で確かめた数を、どの年にも使う（評価の期間 2024 年〜 を見て決めない）。
- 学ぶ行は出走した馬だけ。当てる行は、出走取消を除く全部（発走除外・競走除外の馬にも値を付ける。買い目を決める時刻には出走馬なので）。
出力は reports/地方の予想の作り直し/data/ability-<種類>.parquet（race_id・horse_no・score）。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

FIRST_YEAR, LAST_YEAR = 2019, 2026
PILOT_TRAIN_UNTIL, PILOT_VALID = 2021, 2022
THREADS = int(os.environ.get("LOCAL_REBUILD_THREADS", "6"))          # 通知が止まっている夜は増やしてよい
TREES_FILE = common.DATA / "ability-trees.json"
#: 保存したモデルの置き場（並行記録が読む。この下に、学びの締め日ごとのフォルダ）。
MODELS = common.DATA / "models"
FAMILIES = ("lgb_win", "lgb_top3", "lgb_top2", "lgb_rank", "cat_win", "xgb_win")
LGB_PARAMS = {"learning_rate": 0.04, "num_leaves": 63, "min_data_in_leaf": 300, "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 20.0, "max_bin": 127, "verbose": -1, "num_threads": THREADS, "seed": 20261227}


def load() -> tuple[pd.DataFrame, list[str]]:
    table = pd.read_parquet(common.FEATURES)
    features = [name for name in table.columns if name.startswith("f_")]
    table["won"] = ((table["finish"] == 1) & table["ran"]).astype("int8")
    table["top2"] = ((table["finish"] <= 2) & table["ran"]).astype("int8")
    table["top3"] = ((table["finish"] <= 3) & table["ran"]).astype("int8")
    # 順位学習の答え: 1着 3・2着 2・3着 1・それ以外 0
    table["grade"] = np.select([table["finish"] == 1, table["finish"] == 2, table["finish"] == 3], [3, 2, 1], 0).astype("int8")
    table.loc[~table["ran"], "grade"] = 0
    return table, features


def target_of(family: str) -> str:
    return {"lgb_win": "won", "cat_win": "won", "xgb_win": "won", "lgb_top3": "top3", "lgb_top2": "top2", "lgb_rank": "grade"}[family]


def lgb_fit(family: str, train: pd.DataFrame, features: list[str], trees: int | None, valid: pd.DataFrame | None = None):
    """LightGBM で学ぶ（モデルを返す）。``valid`` があれば、確かめ用の期間で良くならなくなったところで止める。"""
    import lightgbm as lgb

    target = target_of(family)
    params = dict(LGB_PARAMS)
    if family == "lgb_rank":
        params.update(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 3], label_gain=[0, 1, 3, 7], lambdarank_truncation_level=8)
        data = lgb.Dataset(train[features], train[target], group=train.groupby("race_id", sort=False).size().to_numpy())
        sets = [lgb.Dataset(valid[features], valid[target], group=valid.groupby("race_id", sort=False).size().to_numpy())] if valid is not None else []
    else:
        params.update(objective="binary", metric="binary_logloss")
        data = lgb.Dataset(train[features], train[target])
        sets = [lgb.Dataset(valid[features], valid[target])] if valid is not None else []
    callbacks = [lgb.early_stopping(80, verbose=False)] if valid is not None else []
    return lgb.train(params, data, num_boost_round=trees or 3000, valid_sets=sets, callbacks=callbacks)


def fit_predict(family: str, train: pd.DataFrame, test: pd.DataFrame, features: list[str], trees: int | None,
                valid: pd.DataFrame | None = None) -> tuple[np.ndarray, int]:
    """学んで当てる。``valid`` があれば、確かめ用の期間でいちばん良い木の本数を探して返す（``trees`` は上限）。"""
    target = target_of(family)
    if family.startswith("lgb"):
        model = lgb_fit(family, train, features, trees, valid)
        best = model.best_iteration or model.current_iteration()
        return model.predict(test[features], num_iteration=best), int(best)
    if family == "cat_win":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(iterations=trees or 3000, learning_rate=0.06, depth=7, l2_leaf_reg=10, loss_function="Logloss", thread_count=THREADS,
                                   random_seed=20261227, verbose=False, od_type="Iter" if valid is not None else None, od_wait=80 if valid is not None else None)
        model.fit(train[features], train[target], eval_set=(valid[features], valid[target]) if valid is not None else None)
        best = model.get_best_iteration() if valid is not None else (trees or 3000)
        return model.predict_proba(test[features])[:, 1], int(best or trees or 3000)
    if family == "xgb_win":
        import xgboost as xgb

        params = {"objective": "binary:logistic", "eta": 0.05, "max_depth": 7, "min_child_weight": 100, "subsample": 0.8, "colsample_bytree": 0.6,
                  "lambda": 20.0, "tree_method": "hist", "max_bin": 128, "nthread": THREADS, "seed": 20261227, "eval_metric": "logloss"}
        data = xgb.DMatrix(train[features], train[target])
        sets = [(xgb.DMatrix(valid[features], valid[target]), "valid")] if valid is not None else []
        model = xgb.train(params, data, num_boost_round=trees or 3000, evals=sets, early_stopping_rounds=80 if valid is not None else None, verbose_eval=False)
        best = (model.best_iteration + 1) if valid is not None else (trees or 3000)
        return model.predict(xgb.DMatrix(test[features]), iteration_range=(0, best)), int(best)
    raise ValueError(family)


def trees_for(family: str, table: pd.DataFrame, features: list[str]) -> int:
    saved = json.loads(TREES_FILE.read_text(encoding="utf-8")) if TREES_FILE.exists() else {}
    if family in saved:
        return int(saved[family])
    ran = table["ran"]
    train = table[ran & (table["year"] <= PILOT_TRAIN_UNTIL)]
    valid = table[ran & (table["year"] == PILOT_VALID)]
    _, best = fit_predict(family, train, valid, features, None, valid)
    saved = json.loads(TREES_FILE.read_text(encoding="utf-8")) if TREES_FILE.exists() else {}
    saved[family] = best
    TREES_FILE.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return best


def save_final(families: list[str], until: str) -> None:
    """``until`` より前のレース全部で学んだモデルを保存する（並行記録で、その日以後のレースに使う。LightGBM の種類だけ）。"""
    table, features = load()
    base_rows = int((table["ran"] & (table["year"] <= PILOT_TRAIN_UNTIL)).sum())
    train = table[table["ran"] & (table["race_date"].astype(str).str[:10] < until)]
    folder = MODELS / until
    folder.mkdir(parents=True, exist_ok=True)
    for family in families:
        started = time.perf_counter()
        scaled = int(round(trees_for(family, table, features) * (len(train) / base_rows) ** 0.5))
        model = lgb_fit(family, train, features, scaled)
        (folder / f"ability-{family}.txt").write_text(model.model_to_string(), encoding="utf-8")          # 置き場の名前が日本語なので、LightGBM に書かせない
        (folder / f"ability-{family}.json").write_text(json.dumps({"until": until, "rows": len(train), "trees": scaled, "features": features}, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
        print(f"{family}: {until} より前の {len(train):,} 行・木 {scaled} 本で学んで保存（{time.perf_counter() - started:.0f} 秒）", flush=True)


def main() -> None:
    common.lower_priority()
    args = sys.argv[1:]
    if "--final" in args:
        at = args.index("--final")
        until = args[at + 1]
        save_final([name for name in args[:at] + args[at + 2:]] or ["lgb_win"], until)
        return
    families = args or list(FAMILIES)
    table, features = load()
    for family in families:
        started = time.perf_counter()
        trees = trees_for(family, table, features)
        # 2022 年で決めた本数は、2021 年までの行数に合った数。学ぶ行が増える年は、その分だけ増やす
        base_rows = int((table["ran"] & (table["year"] <= PILOT_TRAIN_UNTIL)).sum())
        parts = []
        for year in range(FIRST_YEAR, LAST_YEAR + 1):
            train = table[table["ran"] & (table["year"] < year)]
            test = table[table["year"] == year]
            scaled = int(round(trees * (len(train) / base_rows) ** 0.5))
            score, _ = fit_predict(family, train, test, features, scaled)
            parts.append(pd.DataFrame({"race_id": test["race_id"].to_numpy(), "horse_no": test["horse_no"].to_numpy(), "score": score}))
            print(f"{family} {year}: 学ぶ {len(train):,} 行・木 {scaled} 本・当てる {len(test):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
        pd.concat(parts, ignore_index=True).to_parquet(common.DATA / f"ability-{family}.parquet", index=False)


if __name__ == "__main__":
    main()
