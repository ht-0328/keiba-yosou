"""中央平地重賞だけで学習し、年ごとの予測と未使用期間の買い方の成績を保存する。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "tools")]

from 今週の予想.stakes_forecast import StakesForecast
from 共通 import stakes
from 重賞の買い方.analysis.graded_portfolio import (
    KINDS,
    baseline,
    board,
    choose,
    standard,
    summary,
    supplement,
)
from 重賞の買い方.analysis.graded_strength import FEATURES, features, predict, train

REPORTS = ROOT / "reports"
SOURCE = REPORTS / "重賞の事例から材料を作る"
VALUE = REPORTS / "複勝以外の回収率100超" / "組の期待値"
OUT = REPORTS / "重賞の買い方" / "7回目"
FIRST, TEST = 2018, 2023


def fit_before(x, year):
    past = x[x.day.dt.year < year]
    if not len(past):
        raise ValueError("学習用の過去走がありません")
    return {target: train(past, target) for target in ("win", "place")}


def historical(con):
    con.read_parquet(str(SOURCE / "facts.parquet")).create_view("facts")
    con.read_parquet(str(SOURCE / "stakes_map.parquet")).create_view("stakes_map")
    con.read_parquet(str(VALUE / "marked-2015から.parquet")).create_view("marked")
    targets = con.execute("""
        SELECT f.race_id, f.race_date::date AS day, f.horse_id, f.horse_no, f.grade_code AS grade,
               f.surface,f.venue,f.distance_m,f.finish,f.win_odds,f.win_payout,
               coalesce(f.affiliation='招待' AND f.runs_before=0,false) AS unrated
        FROM facts f JOIN stakes_map s USING (race_id)
        WHERE f.ran AND f.surface IN ('芝','ダート') AND f.grade_code IN ('A','B','C')
        QUALIFY bool_and(coalesce(f.win_odds>0,false)) OVER (PARTITION BY f.race_id)
    """).df()
    x = features(con, targets)
    marked = con.execute("""
        SELECT race_id::varchar AS race_id,horse_id::varchar AS horse_id,probability,mark
        FROM marked SEMI JOIN stakes_map USING (race_id)
    """).df()
    x = x.merge(marked, how="left", on=["race_id", "horse_id"], validate="one_to_one")
    return x


def prior_scores(con, x):
    """従来案の前走別補正も、そのレースより前の開催だけを数える。"""
    con.register("evaluated", x)
    runners = con.execute(stakes.edition_runners_sql("(SELECT race_id, day AS race_date, horse_id FROM evaluated)")).df()
    groups = runners.groupby("target_race_id")
    rows = []
    for rid, horses in x.groupby("race_id"):
        history = groups.get_group(rid)
        for row in StakesForecast.rank(horses.to_dict("records"), history):
            rows.append((rid, row["horse_no"], row["score"]))
    return pd.DataFrame(rows, columns=["race_id", "horse_no", "special_score"])


def ticket_pool(con, x):
    x = x.copy()
    x["excluded"] = x.unrated | x.mark.eq("消")
    for name in ("win", "place"):
        x[name + "_edge"] = np.log(x[name].clip(lower=1e-8) / x["base_" + name].clip(lower=1e-8))
    weights = json.loads((VALUE / "rolling_weights-2015から.json").read_text(encoding="utf-8"))
    pools = [board(con, kind, OUT.parent / "4回目" / f"組_{kind}.parquet", x, weights) for kind in KINDS]
    win = x.loc[~x.excluded & x.win_odds.le(1000)].copy()
    pools.append(
        pd.DataFrame(
            {
                "race_id": win.race_id,
                "kind": "単勝",
                "combo": win.horse_no.astype(str).str.zfill(2),
                "paid": win.win_payout.fillna(0),
                "odds": win.win_odds,
                "floor": 0.0,
                "p0": win.base_win,
                "p1": (win.base_win + win.win) / 2,
                "p2": win.win,
            }
        )
    )
    return pd.concat(pools, ignore_index=True)


def evaluate(pool, ids):
    dev = pool[pool.race_id.str[:4].astype(int) < TEST]
    test = pool[pool.race_id.str[:4].astype(int) >= TEST]
    dev_ids = {r for r in ids if int(r[:4]) < TEST}
    test_ids = set(ids) - dev_ids
    results, options = [], {}
    singles = [(k,) for k in (*KINDS, "単勝")]
    for kinds in [*singles, tuple(KINDS), (*KINDS, "単勝")]:
        for strength in (1, 2):
            for limit in (1, 3, 5):
                label = f"{'・'.join(kinds)} 補正{strength / 2:g} 最大{limit}点"
                bets = choose(dev, strength, kinds, limit)
                if bets.empty:
                    continue
                results.append({"候補": label, "対象": len(dev_ids), **summary(bets)})
                options[label] = (strength, kinds, limit)
    table = pd.DataFrame(results).sort_values("下限5%", ascending=False, kind="stable")
    table.to_csv(OUT / "選択期間.csv", index=False, encoding="utf-8-sig")
    eligible = table[(table.購入レース == len(dev_ids)) & (table.的中レース >= 30)]
    if eligible.empty:
        raise ValueError("全レース参加と的中レース数を満たす候補なし")
    label = eligible.iloc[0]["候補"]
    rule = options[label]
    (OUT / "選択.json").write_text(json.dumps(rule, ensure_ascii=False), encoding="utf-8")
    print("選択", label)
    checks = []
    mixed = supplement(test)
    current = baseline(test)
    extra = mixed[mixed.extra]
    common = set(extra.race_id) & set(current.race_id)
    matched = []
    for name, bets in [("前走別補正", current), ("専用モデル", extra)]:
        same = bets[bets.race_id.isin(common)].assign(stake=100)
        if len(same):
            matched.append({"方法": name, **summary(same)})
    pd.DataFrame(matched).to_csv(OUT / "補完分の同一レース比較.csv", index=False, encoding="utf-8-sig")
    for name, bets in [
        ("現行", current),
        ("通常のみ", standard(test)),
        ("同じ買い方で専用補正なし", choose(test, 0, *rule[1:])),
        ("重賞専用", choose(test, *rule)),
        ("補完案（探索）", mixed),
        ("補完分のみ", mixed[mixed.extra]),
    ]:
        if bets.empty:
            continue
        bets.to_csv(OUT / f"{name}の買い目.csv", index=False, encoding="utf-8-sig")
        for year, group in [("全体", bets), *bets.groupby(bets.race_id.str[:4])]:
            total = len(test_ids) if year == "全体" else sum(r.startswith(year) for r in test_ids)
            checks.append({"方法": name, "年": year, "対象": total, **summary(group)})
    counts = pd.DataFrame(checks)
    counts.to_csv(OUT / "検証期間.csv", index=False, encoding="utf-8-sig")
    print(
        counts[["方法", "年"]]
        .assign(
            全参加=counts.対象 == counts.購入レース,
            判定=np.select([counts.回収率 >= 2, counts.回収率 >= 1], ["目標以上", "元本以上"], default="赤字"),
        )
        .to_string(index=False)
    )


def accuracy(predicted):
    rows = []
    for year, part in predicted.groupby(predicted.day.dt.year):
        for target, limit in (("win", 1), ("place", 3)):
            y = part.finish.between(1, limit).fillna(False).astype(float)
            rows.append(
                {
                    "年": year,
                    "対象": target,
                    "市場のBrier": ((part["base_" + target] - y) ** 2).mean(),
                    "専用のBrier": ((part[target] - y) ** 2).mean(),
                    "頭数": len(part),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "確率の誤差.csv", index=False, encoding="utf-8-sig")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(":memory:") as con:
        con.execute("SET threads=4")
        x = historical(con)
        parts = []
        for year in range(FIRST, x.day.dt.year.max() + 1):
            # スコアを付ける当年の行は学習に渡さない。
            current = x[x.day.dt.year == year]
            current = current[current.probability.notna().groupby(current.race_id).transform("all")]
            if not current.empty:
                parts.append(predict(current, fit_before(x, year)))
        predicted = pd.concat(parts, ignore_index=True)
        predicted = predicted.merge(prior_scores(con, predicted), on=["race_id", "horse_no"], validate="one_to_one")
        predicted.to_parquet(OUT / "年別予測.parquet", index=False)
        accuracy(predicted)
        evaluate(ticket_pool(con, predicted), set(predicted.race_id))
        # 予測専用。上の成績には使用しない。
        model = {"features": FEATURES, "through": str(x.day.max().date()), "models": fit_before(x, x.day.dt.year.max() + 1)}
        (OUT / "重賞専用.json").write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
