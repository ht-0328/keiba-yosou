"""一度も見ていない年（2022 年 7 月〜2023 年 12 月）で、今までのいちばん良い形（a34 の tw）を確かめる。

    uv run python "research/地方の予想の作り直し/analysis/a53_unseen_years.py" build 12     # 予想を作る（成績は数えない）
    uv run python "research/地方の予想の作り直し/analysis/a53_unseen_years.py" report 12    # 成績を数える

- 発走前のオッズは a52 が作った表（data/early-deck-K<K>.parquet）。この年の発走前のオッズは 2026-12-28 に初めて取れたもので、形や線を決めるのに使っていない。
- 勝つ確率: a32 と同じ（年ごと。その年より前の確定オッズと着順だけで学ぶ。種 5 つの平均）。
- オッズの動き: a09 の drift_full と a28 の「勝ったときの動き」。毎月、2022 年 1 月からその月の前の月までの発走前オッズだけで学ぶ。木の本数は前に決めたもの。
- 買い方・期待値の線も、作る期間（2024-07〜2025-06）で決めた値のまま。購入率 10・20・30% の線。
- 結果を見たあとに形や線を直して、同じ年で数え直さない（計画 S8）。見た時刻を data/unseen-access.log に残す。
出力は data/early-plan-K<K>.parquet と reports/地方の予想の作り直し/53-見ていない年の確かめ-K<K>.md。
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("LOCAL_REBUILD_SHAPE", "b5")

import a09_stage2  # noqa: E402
import a16_strategies as plans  # noqa: E402
import a28_value_model as value_model  # noqa: E402
import a30_teacher_full as teacher  # noqa: E402
import a32_transfer as transfer  # noqa: E402
import a34_transfer_plans as transfer_plans  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

FIRST_MONTH, END = "2022-07", "2024-01-01"
HALVES = {"2022 年後半": ("2022-07-01", "2023-01-01"), "2023 年前半": ("2023-01-01", "2023-07-01"), "2023 年後半": ("2023-07-01", "2024-01-01")}


def drifts(deck: pd.DataFrame, offset: int) -> pd.DataFrame:
    """オッズの動きの予想（平均の動き・勝ったときの動き）。月ごとに、その月より前だけで学ぶ。"""
    features = a09_stage2.feature_sets(deck)["full"]
    usable = deck[deck["ran"] & deck["known"] & deck["final_odds"].notna()]
    saved = json.loads((common.DATA / f"stage2-trees-K{offset}.json").read_text(encoding="utf-8"))
    late_deck, late_sets, late = a09_stage2.load(offset)
    assert set(late_sets["full"]) == set(features), sorted(set(late_sets["full"]) ^ set(features))
    build = late[late["race_date"] < a09_stage2.PILOT_VALID_UNTIL]          # 木の本数は、前と同じく作る期間の中だけで決めた値
    rows, winner_trees = int((build["race_date"] < a09_stage2.PILOT_TRAIN_UNTIL).sum()), value_model.pilot(build, late_sets["full"])["drift_win"]
    out = deck[["race_id", "horse_no"]].assign(drift_full=np.nan, drift_win=np.nan)
    month_of, started = deck["race_date"].str[:7], time.perf_counter()
    for month in sorted(month for month in month_of.unique() if month >= FIRST_MONTH):
        train, test = usable[usable["race_date"] < f"{month}-01"], month_of == month
        scale = (len(train) / rows) ** 0.5
        model = a09_stage2.fit(train, features, "drift", max(30, int(round(saved["drift_full"] * scale))), 1)
        out.loc[test, "drift_full"] = model.predict(deck.loc[test, features])
        winners, label, objective = value_model.targets(train)["drift_win"]
        model = value_model.fit(winners, label, objective, features, max(30, int(round(winner_trees * scale))))
        out.loc[test, "drift_win"] = model.predict(deck.loc[test, features])
        print(f"{month}: 学ぶ {len(train):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return out


def build(offset: int) -> None:
    deck = pd.read_parquet(common.DATA / f"early-deck-K{offset}.parquet")
    deck = deck[deck["race_date"] < END].reset_index(drop=True)
    deck["venue_cat"] = deck["venue_cat"].astype("float32")
    moved = drifts(deck, offset)
    deck = deck.merge(moved, on=["race_id", "horse_no"])
    deck = deck[deck["race_date"] >= f"{FIRST_MONTH}-01"].reset_index(drop=True).assign(won_full=np.nan)
    train, features = teacher.load(END)
    rows = transfer.with_materials(deck, [name for name in features if name.startswith("f_")])
    chances = transfer.predict_rows(train, features, rows)
    deck.drop(columns="won_full").merge(chances, on=["race_id", "horse_no"], how="left").to_parquet(common.DATA / f"early-plan-K{offset}.parquet", index=False)


def ready(offset: int) -> pd.DataFrame:
    table = pd.read_parquet(common.DATA / f"early-plan-K{offset}.parquet")
    table["pw_tw"] = frame.normalize_in_race(table.assign(p_close=table["p_close"].fillna(1e-6)), "p_close")
    table["move_tw"] = table["drift_win"].fillna(table["drift_full"]).clip(-1.5, 1.5)
    table["ev_tw"] = table["pw_tw"] * table["win"] * np.exp(table["move_tw"])
    table["order_tw"] = table.groupby("race_id")["pw_tw"].rank(ascending=False, method="first")
    return table


def report(offset: int) -> None:
    with open(common.DATA / "unseen-access.log", "a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} a53_unseen_years.py report K={offset}\n")
    design = transfer_plans.load(offset, False)
    design = design[frame.period_mask(design["race_date"], "作る")]
    table = ready(offset)
    pay, gone, universe = frame.payouts(), frame.refunds(table), frame.universe(table)
    dates, rows, halves = table.drop_duplicates("race_id").set_index("race_id")["race_date"], [], []
    for rate in transfer_plans.RATES:
        line = transfer_plans.line_for(design, "tw", rate)
        done = settle.settle(plans.plan_bets(table, plans.Plan(f"tw {rate:.0%}", p_min=transfer_plans.P_MIN, ev_min=line), "tw"), pay, gone)
        rows.append([f"{rate:.0%}", f"{line:.2f}", *transfer_plans.cells(done, universe)])
        when, bought, cells = done["race_id"].map(dates), done["stake"] > 0, []
        for first, end in HALVES.values():
            part = done[bought & (when >= first) & (when < end)]
            cells.append(f"{common.pct(part['paid'].sum() / max(part['stake'].sum(), 1.0))}（{len(part):,}）")
        halves.append([f"{rate:.0%}", *cells])
    winners = table[(table["won"] == 1) & table["ran"]]
    out = [f"# 見ていない年の確かめ（2022 年 7 月〜2023 年 12 月・発走 {offset} 分前・単勝1点）", "",
           "形・材料・木の本数・期待値の線は、2024 年 7 月〜2025 年 6 月で決めたまま。この年の発走前のオッズは、形を決めるのに使っていない。1点 100 円・払戻は確定の値。", "",
           f"レース {table['race_id'].nunique():,}。勝ち馬の対数尤度: 買う時刻の市場 {np.log(winners['m_prob']).mean():.4f}・予想 {np.log(winners['pw_tw']).mean():.4f}", "",
           common.table(["購入率の線（作る期間）", "期待値の線", *transfer_plans.KEYS, "回収率の 95% の幅"], rows), "", "## 半年ごとの回収率（買ったレースの数）", "",
           common.table(["購入率の線", *HALVES], halves), ""]
    (common.REPORTS / f"53-見ていない年の確かめ-K{offset}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    common.lower_priority()
    {"build": build, "report": report}[sys.argv[1]](int(sys.argv[2]))
