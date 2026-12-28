"""上限の見積もり: 確定の単勝オッズが分かっていたとしたら、単勝でどこまで勝てるか（2021 年〜2026 年 3 月・年ごとに時間の順を守る）。

    uv run python "research/地方の予想の作り直し/analysis/a11_teacher.py"

- 材料は、確定の単勝オッズ（市場の確率・順位）と、オッズを使わない能力の予想（a03 の出力）と、レースの条件。
- 年 Y のレースは、Y より前の年だけで学んだモデルで当てる。木の本数は 2019〜2020 年で学び 2021 年で確かめた数（2021 年の成績は参考）。
- 期待値 = 勝つ確率 × 確定の単勝オッズ。帯ごと・年ごとの回収率を出す。
買う時刻には確定オッズは見えないので、これは「オッズの動きを完全に読めたとき」の上限。実際に買える成績ではない。
出力は reports/地方の予想の作り直し/05-確定オッズが分かっていた場合の上限.md と data/teacher.parquet。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

THREADS = int(os.environ.get("LOCAL_REBUILD_THREADS", "6"))          # 通知が止まっている夜は増やしてよい
EDGES = [0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 2.0, 99]
CONTEXT = ["venue_cat", "f_field", "f_distance_m", "f_class_order", "f_month", "f_race_no", "f_condition_no", "f_is_turf", "f_is_graded", "f_known_fig_share", "f_runs_before",
           "f_log_odds_mean3", "f_beat_market_mean5", "f_jockey_beat_market", "f_trainer_beat_market", "f_visitor", "f_from_jra", "f_interval_days", "f_class_change"]
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 400, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 20.0, "max_bin": 127, "verbose": -1, "num_threads": THREADS, "seed": 1}


def load() -> tuple[pd.DataFrame, list[str]]:
    names = pd.read_parquet(common.FEATURES).columns
    base = ["race_id", "horse_no", "race_date", "year", "venue", "ran", "finish", "win_odds", "popularity", "win_payout", "venue_cat"]
    table = pd.read_parquet(common.FEATURES, columns=base + [name for name in CONTEXT if name in names and name not in base], filters=[("year", ">=", 2019)])
    abilities = []
    for path in sorted(common.DATA.glob("ability-*.parquet")):
        family = path.stem.split("-", 1)[1]
        table = table.merge(pd.read_parquet(path).rename(columns={"score": f"a_{family}"}), on=["race_id", "horse_no"], how="left")
        abilities.append(f"a_{family}")
    table = table[table["ran"] & (table["win_odds"] > 0) & (table["race_date"] < common.TEST_FROM)].copy()          # 最後の評価の期間は読まない
    table["won"] = (table["finish"] == 1).astype("int8")
    inverse = 1.0 / table["win_odds"]
    table["m_prob"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    table["m_log_prob"] = np.log(table["m_prob"])
    table["m_log_odds"] = np.log(table["win_odds"])
    table["m_rank"] = table.groupby("race_id")["win_odds"].rank(method="first")
    table["m_top1"] = table.groupby("race_id")["m_prob"].transform("max")
    table["m_entropy"] = (-(table["m_prob"] * table["m_log_prob"])).groupby(table["race_id"]).transform("sum")
    extra = []
    for name in abilities:
        table[f"{name}_c"] = table[name] - table.groupby("race_id")[name].transform("mean")
        table[f"{name}_rank"] = table.groupby("race_id")[name].rank(ascending=False, method="first")
        extra += [f"{name}_c", f"{name}_rank"]
    if "a_lgb_win" in table:
        share = table["a_lgb_win"] / table.groupby("race_id")["a_lgb_win"].transform("sum")
        table["a_vs_market"] = np.log(share.clip(lower=1e-6) / table["m_prob"])
        extra.append("a_vs_market")
    features = ["m_prob", "m_log_prob", "m_log_odds", "m_rank", "m_top1", "m_entropy", *abilities, *extra, *[name for name in CONTEXT if name in table.columns]]
    table["venue_cat"] = table["venue_cat"].astype("float32")
    return table, features


def band_rows(part: pd.DataFrame, races: int) -> list[list[object]]:
    rows = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        chosen = part[(part["ev"] >= low) & (part["ev"] < high)]
        if chosen.empty:
            continue
        rows.append([f"{low:.2f}〜{high:.2f}" if high < 99 else f"{low:.2f}〜", f"{len(chosen):,}", common.pct(chosen["race_id"].nunique() / races), common.pct(chosen["won"].mean()),
                     common.pct(chosen["win_payout"].sum() / (100 * len(chosen))), f"{chosen['win_odds'].median():.1f}"])
    return rows


def main() -> None:
    common.lower_priority()
    table, features = load()
    pilot = lgb.train(PARAMS, lgb.Dataset(table.loc[table["year"] <= 2020, features], table.loc[table["year"] <= 2020, "won"]), num_boost_round=3000,
                      valid_sets=[lgb.Dataset(table.loc[table["year"] == 2021, features], table.loc[table["year"] == 2021, "won"])], callbacks=[lgb.early_stopping(80, verbose=False)])
    trees, base_rows = int(pilot.best_iteration), int((table["year"] <= 2020).sum())
    print(f"木の本数 {trees}", flush=True)
    table["p"] = np.nan
    for year in range(2021, 2027):
        train = table[table["year"] < year]
        model = lgb.train(PARAMS, lgb.Dataset(train[features], train["won"]), num_boost_round=int(round(trees * (len(train) / base_rows) ** 0.5)))
        mask = table["year"] == year
        table.loc[mask, "p"] = model.predict(table.loc[mask, features])
        print(f"{year}: 学ぶ {len(train):,} 行", flush=True)
    done = table[table["p"].notna()].copy()
    done["pw"] = done["p"] / done.groupby("race_id")["p"].transform("sum")
    done["ev"] = done["pw"] * done["win_odds"]
    done[["race_id", "horse_no", "pw", "ev"]].to_parquet(common.DATA / "teacher.parquet", index=False)
    head = ["期待値の帯", "頭数", "レースの割合", "的中率", "回収率", "確定オッズの中央"]
    out = ["# 確定の単勝オッズが分かっていた場合の上限（単勝）", "",
           "確定の単勝オッズ（買う時刻には見えない）と能力の予想から勝つ確率を作り、期待値 = 勝つ確率 × 確定オッズ の帯ごとに、全部買ったときの回収率。",
           "年 Y のレースは Y より前の年だけで学んだモデルで当てている。**実際に買える成績ではなく、オッズの動きを完全に読めたときの上限**。", "",
           "## 全体（2022 年〜2026 年 3 月）", "", common.table(head, band_rows(done[done["year"] >= 2022], done.loc[done["year"] >= 2022, "race_id"].nunique())), ""]
    rows = []
    for year, part in done.groupby("year"):
        races = part["race_id"].nunique()
        for low in (1.0, 1.1, 1.2, 1.35, 1.5):
            chosen = part[part["ev"] >= low]
            rows.append([int(year), f"{low:.2f} 以上", f"{len(chosen):,}", common.pct(chosen["race_id"].nunique() / races), common.pct(chosen["won"].mean()),
                         common.pct(chosen["win_payout"].sum() / (100 * max(len(chosen), 1))), f"{chosen['win_odds'].median():.1f}"])
    out += ["## 年ごと（期待値の線ごと）", "", common.table(["年", "期待値", "頭数", "レースの割合", "的中率", "回収率", "確定オッズの中央"], rows), ""]
    rows = []
    recent = done[done["year"] >= 2022]
    for low, high in ((1, 2), (2, 4), (4, 8), (8, 15), (15, 30), (30, 60), (60, 9999)):
        chosen = recent[(recent["ev"] >= 1.1) & (recent["win_odds"] >= low) & (recent["win_odds"] < high)]
        rows.append([f"{low}〜{high if high < 9999 else ''}倍", f"{len(chosen):,}", common.pct(chosen["won"].mean()), common.pct(chosen["win_payout"].sum() / (100 * max(len(chosen), 1)))])
    out += ["## 期待値 1.10 以上の馬の、確定オッズの帯ごと（2022 年〜2026 年 3 月）", "", common.table(["確定オッズ", "頭数", "的中率", "回収率"], rows), ""]
    rows = []
    for venue, part in recent.groupby("venue"):
        chosen = part[part["ev"] >= 1.1]
        rows.append([venue, f"{len(chosen):,}", common.pct(chosen["race_id"].nunique() / part["race_id"].nunique()), common.pct(chosen["won"].mean()),
                     common.pct(chosen["win_payout"].sum() / (100 * max(len(chosen), 1)))])
    out += ["## 期待値 1.10 以上の馬の、競馬場ごと（2022 年〜2026 年 3 月）", "", common.table(["競馬場", "頭数", "レースの割合", "的中率", "回収率"], rows), ""]
    (common.REPORTS / "05-確定オッズが分かっていた場合の上限.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
