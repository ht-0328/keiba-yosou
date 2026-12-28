"""上限のいちばん強い見積もり: 確定の単勝オッズを出発点にして、持っている材料を全部足すと、単勝でどこまで取れるか。

    uv run python "research/地方の予想の作り直し/analysis/a30_teacher_full.py"

a11 の上限は、材料が「能力の予想＋レースの条件」だけだった。ここでは材料を全部（オッズを使わない材料 約200個＋能力の予想）入れ、
学び方も「確定の市場の確率が出発点・木は市場からのずれだけを学ぶ・レースの中の勝ち馬をじかに当てる」にする（市場に足せるものを、いちばん見つけやすい形）。
これでも期待値の高い馬の回収率が 120% に届かないなら、「持っている材料は、確定の市場にほとんど織り込まれている」と言える。

- 年 Y のレースは、Y より前の年（2019 年〜）だけで学んだモデルで当てる（2022〜2026 年。2026 年は 3 月まで）。木の本数は 2019〜2020 年で学び 2021 年で確かめた数。
- 期待値 = 勝つ確率 × 確定の単勝オッズ。確定オッズは買う時刻には見えないので、実際に買える成績ではない（上限）。
最後の評価の期間（2026-04〜）は読まない。出力は reports/地方の予想の作り直し/30-全部の材料を足した上限.md と data/teacher-full.parquet。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a08_deck  # noqa: E402
import a21_softmax  # noqa: E402
import common  # noqa: E402

THREADS = int(os.environ.get("LOCAL_REBUILD_THREADS", "6"))
PARAMS = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 400, "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 20.0,
          "max_bin": 63, "verbose": -1, "num_threads": THREADS, "seed": 1}
MAX_TREES, STEP = 600, 50
EDGES = [0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 2.0, 99]
SPANS = {"2022〜2023 年": ("2022-01-01", "2024-01-01"), "2024-01〜2025-06": ("2024-01-01", common.VALID_FROM), "2025-07〜2026-03": (common.VALID_FROM, common.TEST_FROM)}
KEYS = ["race_id", "horse_no", "race_date", "year", "venue", "ran", "finish", "win_odds", "win_payout", "venue_cat"]


def load(until: str = common.TEST_FROM) -> tuple[pd.DataFrame, list[str]]:
    """学ぶ側の表（出走して確定オッズのある馬・勝ち馬がちょうど1頭のレース）と、材料の名前。``until`` より前のレースだけ読む。"""
    names = list(pd.read_parquet(common.FEATURES, columns=None, filters=[("year", "==", 2019)]).columns)
    materials = [name for name in names if name.startswith("f_")]
    table = pd.read_parquet(common.FEATURES, columns=KEYS + materials, filters=[("year", ">=", 2019)])
    table = table[(table["race_date"] < until) & table["ran"] & (table["win_odds"] > 0)].copy()
    table[materials] = table[materials].astype("float32")
    abilities = []
    for family in a08_deck.abilities():          # 使う種類は a08 と同じ（あとから別の種類ができても変わらない）
        name = f"a_{family}"
        table = table.merge(pd.read_parquet(common.DATA / f"ability-{family}.parquet").rename(columns={"score": name}), on=["race_id", "horse_no"], how="left")
        table[f"{name}_c"] = table[name] - table.groupby("race_id")[name].transform("mean")
        table[f"{name}_rank"] = table.groupby("race_id")[name].rank(ascending=False, method="first")
        abilities += [name, f"{name}_c", f"{name}_rank"]
    table["won"] = (table["finish"] == 1).astype("int8")
    inverse = 1.0 / table["win_odds"]
    table["m_prob"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    table["m_log_prob"] = np.log(table["m_prob"])
    table["m_rank"] = table.groupby("race_id")["win_odds"].rank(method="first")
    table["m_top1"] = table.groupby("race_id")["m_prob"].transform("max")
    table["m_entropy"] = (-(table["m_prob"] * table["m_log_prob"])).groupby(table["race_id"]).transform("sum")
    table["venue_cat"] = table["venue_cat"].astype("float32")
    winners = table.groupby("race_id")["won"].transform("sum")
    table = table[winners == 1].sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)          # 勝ち馬がちょうど1頭のレースだけ
    return table, ["m_prob", "m_log_prob", "m_rank", "m_top1", "m_entropy", "venue_cat", *abilities, *materials]


def fit(train: pd.DataFrame, features: list[str], trees: int) -> lgb.Booster:
    offset = train["m_log_prob"].to_numpy(dtype=float)
    starts = a21_softmax.race_starts(train["race_id"])
    label = train["won"].to_numpy(dtype=float)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = a21_softmax.group_softmax(preds + offset, starts)
        return p - label, np.maximum(p * (1.0 - p), 1e-6)

    return lgb.train(dict(PARAMS, objective=objective), lgb.Dataset(train[features], label), num_boost_round=trees)


def log_likelihood(part: pd.DataFrame, name: str) -> float:
    return float(np.log(part.loc[part["won"] == 1, name].clip(lower=1e-6)).mean())


def band_rows(part: pd.DataFrame) -> list[list[object]]:
    races = part["race_id"].nunique()
    rows = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        chosen = part[(part["ev"] >= low) & (part["ev"] < high)]
        if chosen.empty:
            continue
        paid = chosen["win_payout"].fillna(0) / 100.0
        top5 = paid.nlargest(5).sum()
        rows.append([f"{low:.2f}〜{high:.2f}" if high < 99 else f"{low:.2f}〜", f"{len(chosen):,}", common.pct(chosen["race_id"].nunique() / races), common.pct(chosen["won"].mean()),
                     common.pct(paid.mean()), common.pct((paid.sum() - top5) / max(len(chosen) - 5, 1)), f"{chosen['win_odds'].median():.1f}"])
    return rows


def main() -> None:
    common.lower_priority()
    started = time.perf_counter()
    table, features = load()
    print(f"{len(table):,} 行・材料 {len(features)} 個（{time.perf_counter() - started:.0f} 秒）", flush=True)
    early, check = table[table["year"] <= 2020], table[table["year"] == 2021]
    model = fit(early, features, MAX_TREES)
    scores = {}
    for trees in range(STEP, MAX_TREES + 1, STEP):
        raw = model.predict(check[features], raw_score=True, num_iteration=trees)
        p = a21_softmax.group_softmax(raw + check["m_log_prob"].to_numpy(dtype=float), a21_softmax.race_starts(check["race_id"]))
        scores[trees] = float(np.log(np.clip(p[(check["won"] == 1).to_numpy()], 1e-6, None)).mean())
    best = max(scores, key=scores.get)
    print("木の本数ごとの対数尤度（2021 年）:", {trees: round(value, 4) for trees, value in scores.items()}, f"市場 {log_likelihood(check, 'm_prob'):.4f}", flush=True)
    table["pw"] = np.nan
    for year in range(2022, 2027):
        train, mask = table[table["year"] < year], table["year"] == year
        if not mask.any():
            continue
        model = fit(train, features, max(30, int(round(best * (len(train) / len(early)) ** 0.5))))
        part = table[mask]
        raw = model.predict(part[features], raw_score=True)
        table.loc[mask, "pw"] = a21_softmax.group_softmax(raw + part["m_log_prob"].to_numpy(dtype=float), a21_softmax.race_starts(part["race_id"]))
        print(f"{year}: 学ぶ {len(train):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    done = table[table["pw"].notna()].copy()
    done["ev"] = done["pw"] * done["win_odds"]
    done[["race_id", "horse_no", "pw", "ev"]].to_parquet(common.DATA / "teacher-full.parquet", index=False)
    small = pd.read_parquet(common.DATA / "teacher.parquet").rename(columns={"pw": "pw_small"})[["race_id", "horse_no", "pw_small"]]
    done = done.merge(small, on=["race_id", "horse_no"], how="left")
    done["pw_small"] = done["pw_small"] / done.groupby("race_id")["pw_small"].transform("sum")
    out = ["# 全部の材料を足した上限（単勝・確定オッズが分かっていた場合）", "",
           "確定の市場の確率を出発点にして、持っている材料（オッズを使わない材料と能力の予想）を全部足した勝つ確率。期待値 = 勝つ確率 × 確定の単勝オッズ。",
           "**実際に買える成績ではない（上限）**。最後の評価の期間（2026-04〜）は含めていない。", ""]
    rows = []
    for name, (first, end) in SPANS.items():
        part = done[(done["race_date"] >= first) & (done["race_date"] < end)]
        rows.append([name, f"{part['race_id'].nunique():,}", f"{log_likelihood(part, 'm_prob'):.4f}", f"{log_likelihood(part, 'pw_small'):.4f}", f"{log_likelihood(part, 'pw'):.4f}"])
    out += ["## 勝ち馬の対数尤度（0 に近いほど良い）", "", common.table(["期間", "レース", "確定の市場", "市場＋能力の予想（a11）", "市場＋全部の材料"], rows), ""]
    head = ["期待値の帯", "頭数", "レースの割合", "的中率", "回収率", "上位5件を除く", "確定オッズの中央"]
    for name, (first, end) in SPANS.items():
        out += [f"## 期待値の帯ごと: {name}", "", common.table(head, band_rows(done[(done["race_date"] >= first) & (done["race_date"] < end)])), ""]
    (common.REPORTS / "30-全部の材料を足した上限.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
