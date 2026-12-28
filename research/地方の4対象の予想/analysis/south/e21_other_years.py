"""別の年での確かめ: もう見た3期間で見つけた「どのレース・どの組が良いか」が、見つけるのに使っていない年（2022 年 1 月〜2024 年 6 月）でも同じ向きに出るか。

    python e21_other_years.py            # 出力は south/data/seen/other-years.csv

- この年の発走前のオッズは手元に無いので、確定オッズを使う。**確定オッズは買う時刻には分からないので、ここの回収率では買えない**（どれも高めに出る）。見るのは、2つに分けたときの差だけ。
- 予想は、前の研究の「材料の先生」（年ごとに、それより前の年だけで学んだもの）。決めた方式の予想とは別のもの。
- 分け方は4つ（SPLITS）。線は決めた方式と同じ（枠連 1.20 を5点まで・単勝 1.10）を主にする。1つめの分け方だけは、ほかの4通りの線でも向きが変わらないかを見る。
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
import pandas as pd
import setup

import base
import common
import e05_pair_ceiling as ceiling
import outcomes
import seen
import settle as old

YEARS = {"2022年": ("2022-01-01", "2023-01-01"), "2023年": ("2023-01-01", "2024-01-01"), "2024年1〜6月": ("2024-01-01", "2024-07-01")}
WHOLE = "2022年1月〜2024年6月"
MAIN = (1.20, 1.10)
LINES = (MAIN, (1.10, 1.05), (1.10, 1.10), (1.20, 1.20), (1.30, 1.10))
Halves = tuple[pd.DataFrame, pd.DataFrame]


def candidates() -> pd.DataFrame:
    """確定オッズで値を付けた、枠連と単勝の候補（当たる確率 1% 以上）。gap は、レースの「予想と市場の違い」（Σ 予想×log(予想 ÷ 市場)）。"""
    horses = ceiling.horses()
    inverse = 1.0 / horses["win_odds"]
    market = inverse / inverse.groupby(horses["race_id"]).transform("sum")
    gap = (horses["p"] * np.log(horses["p"].clip(lower=1e-6) / market.clip(lower=1e-6))).groupby(horses["race_id"]).sum()
    paid = pd.read_parquet(base.DATA / "payouts.parquet")
    paid = paid[paid["a"] > 0].groupby(["race_id", "ticket", "a", "b"], as_index=False)["payout"].sum()
    single = pd.DataFrame({"race_id": horses["race_id"], "ticket": "単勝", "a": horses["horse_no"].astype(int), "b": 0, "p": horses["p"], "ev": horses["p"] * horses["win_odds"], "frame_of": horses["frame_no"]})
    frames = pd.read_parquet(setup.DATA / "pair-ceiling.parquet", filters=[("ticket", "==", "枠連")])
    frames = pd.DataFrame({"race_id": frames["race_id"], "ticket": "枠連", "a": frames["a"], "b": frames["b"], "p": frames["qp"], "ev": frames["qp"] * frames["odds"]})
    table = pd.concat([single, frames], ignore_index=True).merge(paid, on=seen.KEYS, how="left")
    dates = horses.drop_duplicates("race_id").set_index("race_id")["race_date"]
    return table[table["p"] >= outcomes.LEAST].assign(date=lambda t: t["race_id"].map(dates), gap=lambda t: t["race_id"].map(gap), back=lambda t: t["payout"].fillna(0.0) / 100.0)


def races_with(picks: pd.DataFrame, ticket: str) -> pd.Series:
    return picks["race_id"].isin(set(picks.loc[picks["ticket"] == ticket, "race_id"]))


def by_single(picks: pd.DataFrame) -> Halves:
    frames, found = picks["ticket"] == "枠連", races_with(picks, "単勝")
    return picks[frames & found], picks[frames & ~found]


def by_axis(picks: pd.DataFrame) -> Halves:
    axis = picks["race_id"].map(picks[picks["ticket"] == "単勝"].set_index("race_id")["frame_of"])
    frames, inside = (picks["ticket"] == "枠連") & axis.notna(), (picks["a"] == axis) | (picks["b"] == axis)
    return picks[frames & inside], picks[frames & ~inside]


def by_both(picks: pd.DataFrame) -> Halves:
    both = races_with(picks, "単勝") & races_with(picks, "枠連")
    return picks[both], picks[~both]


def by_gap(picks: pd.DataFrame) -> Halves:
    large = picks["gap"] >= picks.drop_duplicates("race_id")["gap"].median()
    return picks[large], picks[~large]


SPLITS: dict[str, Callable[[pd.DataFrame], Halves]] = {
    "枠連: 単勝でも線を超えた馬がいるレース − いないレース": by_single,
    "枠連（単勝でも線を超えた馬がいるレースの中）: その馬の枠を含む組 − 含まない組": by_axis,
    "買い目の全部: 単勝と枠連の両方が出たレース − 残り": by_both,
    "買い目の全部: 予想と市場の違いが大きい半分のレース − 残り": by_gap,
}


def days(rows: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"stake": rows.groupby("date").size() * 100.0, "paid": rows.groupby("date")["back"].sum() * 100.0})


def compare(some: pd.DataFrame, split: Callable[[pd.DataFrame], Halves]) -> dict:
    """2つに分けた回収率と、差の 95% の幅。"""
    left, right = split(some)
    gap, low, high = old.difference_interval(days(left), days(right))
    return {"前の点数": len(left), "前の回収率": left["back"].mean(), "後の点数": len(right), "後の回収率": right["back"].mean(), "差": gap, "差の下": low, "差の上": high}


def main() -> None:
    common.lower_priority()
    table, rows = candidates(), []
    spans = YEARS | {WHOLE: (YEARS["2022年"][0], YEARS["2024年1〜6月"][1])}
    for line in LINES:
        picks = outcomes.picked(table, frame_ev=line[0], single_ev=line[1])
        for title, split in SPLITS.items() if line == MAIN else list(SPLITS.items())[:1]:
            rows += [{"分け方": title, "枠連の線": line[0], "単勝の線": line[1], "期間": name, **compare(picks[(picks["date"] >= first) & (picks["date"] < end)], split)} for name, (first, end) in spans.items()]
    out = pd.DataFrame(rows)
    out.to_csv(seen.FOLDER / "other-years.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
