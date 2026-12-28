"""線の選び方: 期待値の線 × 当たる確率の下限 × 点の選び方 × 券種 を、作り方の違う予想 × 2つの時刻で数えて平均する。

1つの予想での回収率は、少しの違いで ±8 ポイントほど動く。同じ形を、作り方の違う予想で何度も数えて平均すると、形そのものの良し悪しが見えやすくなる（同じレースなので、独立した確かめではない）。
線は「作る」の平均（上位5件を除いた回収率）で選ぶ。「選ぶ」は確かめるだけ。
    python e12_grid.py
出力は south/data/grid.csv と 試した方式.csv（分類「線の格子」。予想の平均）。
"""

from __future__ import annotations

import csv
import itertools
import sys

import numpy as np
import pandas as pd
import setup

import bench
import common
import e11_plans2 as shapes
import terms

LINES, FLOORS = (1.0, 1.05, 1.10, 1.15, 1.20), (0.01, 0.03, 0.05, 0.08, 0.10)
KINDS = {"単勝＋枠連＋枠単": ("単勝", "枠連", "枠単"), "単勝＋枠連": ("単勝", "枠連"), "枠連＋枠単": ("枠連", "枠単"), "単勝": ("単勝",), "枠連": ("枠連",)}
WAYS = ("全部", "券種を1つ", "1点", "3点まで")
MODELS = ("all", "south", "heavy", "alone", "all+south", "前の研究")


def tables() -> dict[str, pd.DataFrame]:
    out = {}
    for offset, name in itertools.product((14, 12), MODELS):
        path = setup.DATA / f"cands-K{15 if offset == 14 else offset}.parquet" if name == "前の研究" else terms.path(offset, name)
        table = pd.read_parquet(path, columns=["race_id", "race_date", "ticket", "a", "b", "p", "pay", "ev", "paid"])
        out[f"{name}-{offset}"] = shapes.good(table, min(LINES))
    return out


def narrowed(pool: pd.DataFrame, way: str) -> pd.DataFrame:
    if way == "券種を1つ":
        return shapes.one_ticket(pool)
    if way == "全部":
        return pool
    order = pool.sort_values(["race_id", "gain"], ascending=[True, False])
    return order[order.groupby("race_id").cumcount() < (1 if way == "1点" else 3)]


def score(pool: pd.DataFrame) -> dict[str, float]:
    """当たる確率に比例して賭けたときの、期間ごとの回収率・上位5件を除いた回収率・買ったレースの数・的中率。"""
    weight = pool["p"] / pool.groupby("race_id")["p"].transform("sum")
    races = pd.DataFrame({"race_id": pool["race_id"], "date": pool["race_date"], "back": weight * pool["paid"]}).groupby("race_id").agg(date=("date", "first"), back=("back", "sum"))
    out = {}
    for name, (first, end) in setup.PERIODS.items():
        back = races.loc[(races["date"] >= first) & (races["date"] < end), "back"]
        out |= {name: back.mean(), f"{name}除5": (back.sum() - back.nlargest(5).sum()) / max(len(back), 1), f"{name}R": len(back), f"{name}的中": (back > 0).mean()}
    return out


def record(grid: pd.DataFrame, count: int) -> None:
    with setup.TRIED.open(encoding="utf-8-sig", newline="") as handle:
        keep = [row for row in csv.reader(handle) if row[0] != "線の格子"]
    for row in grid.to_dict("records"):
        named = f"{row['券種']} 確率{row['確率の下限']:.0%}以上 期待値{row['期待値']:.2f}以上 {row['選び方']}"
        keep += [["線の格子", named, name, int(row[f"{name}R"]), common.pct(row[f"{name}購入率"]), common.pct(row[f"{name}的中"]), common.pct(row[name]), "", "", common.pct(row[f"{name}除5"]), f"予想 {count} 通りの平均"] for name in setup.PERIODS]
    with setup.TRIED.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(keep)


def main() -> None:
    common.lower_priority()
    pools, rows = tables(), []
    for title, kinds in KINDS.items():
        for floor, line, way in itertools.product(FLOORS, LINES, WAYS):
            if len(kinds) == 1 and way == "券種を1つ":
                continue
            found = [score(narrowed(pool[pool["ticket"].isin(kinds) & (pool["p"] >= floor) & (pool["ev"] >= line)], way)) for pool in pools.values()]
            table = pd.DataFrame(found, index=list(pools))
            rows.append({"券種": title, "確率の下限": floor, "期待値": line, "選び方": way, **table.mean().to_dict(), "作る最低": table["作る"].min(), "選ぶ最低": table["選ぶ"].min()})
    grid, dates = pd.DataFrame(rows), bench.races()["date"]
    for name, (first, end) in setup.PERIODS.items():
        grid[f"{name}購入率"] = grid[f"{name}R"] / int(dates.between(first, end, inclusive="left").sum())
    grid.to_csv(setup.DATA / "grid.csv", index=False, encoding="utf-8-sig")
    record(grid, len(pools))
    link = float(np.corrcoef(grid["作る除5"].rank(), grid["選ぶ除5"].rank())[0, 1])
    print(f"{len(grid)} 形・予想 {len(pools)} 通り。順位のつながり（上位5件を除いた回収率、作る↔選ぶ）{link:+.2f}・平均 作る {grid['作る'].mean():.3f} 選ぶ {grid['選ぶ'].mean():.3f}")
    shown = ["券種", "確率の下限", "期待値", "選び方", "作る", "作る除5", "作る購入率", "作る的中", "作る最低", "選ぶ", "選ぶ除5", "選ぶ購入率", "選ぶ的中", "選ぶ最低"]
    print(grid.sort_values("作る除5", ascending=False)[shown].head(30).round(3).to_string())
    for name in ("券種", "確率の下限", "期待値", "選び方"):
        print(grid.groupby(name)[["作る", "作る除5", "作る購入率", "選ぶ", "選ぶ除5", "選ぶ購入率"]].mean().round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
