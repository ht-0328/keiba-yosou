"""学習方法を変える: レースの中の勝ち馬を当てる学習（レースごとに確率の合計が 1）に、市場の確率を出発点として入れる。

    uv run python "research/地方の予想の作り直し/analysis/a21_softmax.py" 12

- 今の2段目（a09）は「その馬が勝つか」を1頭ずつ当てて、あとでレースの中の合計を 1 にそろえている。
- ここでは、点数 = log(買う時刻の市場の確率) ＋ 木が足す分 とし、レースの中の softmax の確率で勝ち馬の対数尤度をじかに良くする
  （木が学ぶのは「市場からのずれ」だけ）。材料は a09 の full と同じ。
- 月 M のレースは、M の 1 日より前のレースだけで学んだモデルで当てる。木の本数は 2024 年で学び 2025 年 1〜6 月で確かめた数。
最後の評価の期間は当てない・読まない。出力は data/softmax-K<K>.parquet と reports/地方の予想の作り直し/22-学習方法の比べ.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a09_stage2  # noqa: E402
import a16_strategies  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

PARAMS = {"learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
          "max_bin": 127, "verbose": -1, "num_threads": a09_stage2.THREADS, "seed": 1}
MAX_TREES = 800
STEP = 50
PLAN = a16_strategies.PLANS["B バランス型"]


def group_softmax(score: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """レースごと（``starts`` = 各レースの最初の行の位置。行はレースの順に並んでいる）の softmax。"""
    top = np.repeat(np.maximum.reduceat(score, starts), np.diff(np.append(starts, len(score))))
    value = np.exp(score - top)
    total = np.repeat(np.add.reduceat(value, starts), np.diff(np.append(starts, len(score))))
    return value / total


def race_starts(race_id: pd.Series) -> np.ndarray:
    codes = race_id.to_numpy()
    return np.flatnonzero(np.append(True, codes[1:] != codes[:-1]))


def training_rows(table: pd.DataFrame) -> pd.DataFrame:
    """学べる行（出走して確定オッズのある馬）のうち、勝ち馬がちょうど1頭いるレースだけ。レースの順に並べる。"""
    usable = table[table["ran"] & table["known"] & table["final_odds"].notna()]
    winners = usable.groupby("race_id")["won"].transform("sum")
    return usable[winners == 1].sort_values(["race_date", "race_id", "horse_no"])


def fit(train: pd.DataFrame, features: list[str], trees: int) -> lgb.Booster:
    offset = train["m_log_prob"].to_numpy(dtype=float)
    starts = race_starts(train["race_id"])
    label = train["won"].to_numpy(dtype=float)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = group_softmax(preds + offset, starts)
        return p - label, np.maximum(p * (1.0 - p), 1e-6)

    return lgb.train(dict(PARAMS, objective=objective), lgb.Dataset(train[features], label), num_boost_round=trees)


def predict(model: lgb.Booster, part: pd.DataFrame, features: list[str], trees: int | None = None) -> np.ndarray:
    """レースの中で合計 1 の勝つ確率（``part`` はレースの順に並んでいること）。"""
    raw = model.predict(part[features], raw_score=True, num_iteration=trees)
    return group_softmax(raw + part["m_log_prob"].to_numpy(dtype=float), race_starts(part["race_id"]))


def winner_log_likelihood(part: pd.DataFrame, p: np.ndarray) -> float:
    winners = ((part["won"] == 1) & part["ran"]).to_numpy()
    return float(np.log(np.clip(p[winners], 1e-6, None)).mean())


def pilot(rows: pd.DataFrame, features: list[str]) -> tuple[int, int]:
    train = rows[rows["race_date"] < a09_stage2.PILOT_TRAIN_UNTIL]
    valid = rows[(rows["race_date"] >= a09_stage2.PILOT_TRAIN_UNTIL) & (rows["race_date"] < a09_stage2.PILOT_VALID_UNTIL)]
    model = fit(train, features, MAX_TREES)
    scores = {trees: winner_log_likelihood(valid, predict(model, valid, features, trees)) for trees in range(STEP, MAX_TREES + 1, STEP)}
    best = max(scores, key=scores.get)
    print("木の本数ごとの対数尤度（作る期間の中で確かめ）:", {trees: round(value, 4) for trees, value in scores.items()}, flush=True)
    return best, len(train)


def payback(part: pd.DataFrame, name: str) -> tuple[float, int]:
    value = part[name] * part["win"] * np.exp(part["drift_full"].clip(-1.5, 1.5))
    pool = part[(part[name] >= PLAN.p_min) & (value >= PLAN.ev_min)]
    chosen = pool.loc[value.loc[pool.index].groupby(pool["race_id"]).idxmax()]
    chosen = chosen[chosen["ran"]]
    return (float(chosen["win_payout"].fillna(0).sum() / (100 * len(chosen))), len(chosen)) if len(chosen) else (float("nan"), 0)


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    deck = pd.read_parquet(common.DATA / f"deck-K{offset}.parquet")
    deck = deck[deck["race_date"] < common.TEST_FROM].sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    deck["venue_cat"] = deck["venue_cat"].astype("float32")
    features = a09_stage2.feature_sets(deck)["full"]
    rows = training_rows(deck)
    trees, base_rows = pilot(rows, features)
    print(f"木の本数 {trees}（学ぶ行 {base_rows:,}）", flush=True)
    months = sorted(month for month in deck["race_date"].str[:7].unique() if month >= a09_stage2.FIRST_MONTH)
    deck["p_soft"] = np.nan
    started = time.perf_counter()
    for month in months:
        train = rows[rows["race_date"] < f"{month}-01"]
        test = deck[deck["race_date"].str[:7] == month]
        model = fit(train, features, max(30, int(round(trees * (len(train) / base_rows) ** 0.5))))
        deck.loc[test.index, "p_soft"] = predict(model, test, features)
        print(f"{month}: 学ぶ {len(train):,} 行・当てる {len(test):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    deck.loc[deck["p_soft"].notna(), ["race_id", "horse_no", "p_soft"]].to_parquet(common.DATA / f"softmax-K{offset}.parquet", index=False)
    table = frame.deck(offset, "作る＋選ぶ").merge(deck[["race_id", "horse_no", "p_soft"]], on=["race_id", "horse_no"], how="left")
    table["p_binary"] = frame.normalize_in_race(table, "won_full")
    table["p_mix"] = (table["p_binary"] + table["p_soft"]) / 2
    rows_out = []
    for period in ("作る", "選ぶ"):
        part = table[frame.period_mask(table["race_date"], period)]
        for label, name in (("買う時刻の市場", "m_prob"), ("今の2段目（1頭ずつ当てる）", "p_binary"), ("レースの中の勝ち馬を当てる＋市場が出発点", "p_soft"), ("2つの平均", "p_mix")):
            rate, count = payback(part, name) if name != "m_prob" else (float("nan"), 0)
            rows_out.append([period, label, f"{winner_log_likelihood(part, part[name].to_numpy()):.4f}", common.pct(rate), f"{count:,}" if count else "－"])
    out = [f"# 学習方法の比べ（買う時刻の 1 着の予想・発走 {offset} 分前）", "",
           "「B の回収率」は、勝つ確率 5% 以上・期待値 1.15 以上の馬の単勝1点（期待値に使うオッズの動きの予想は、どれも今の2段目のもの）。最後の評価の期間は含めていない。", "",
           common.table(["期間", "予想", "勝ち馬の対数尤度", "B の回収率", "買ったレース"], rows_out), ""]
    (common.REPORTS / "22-学習方法の比べ.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
