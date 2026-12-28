"""買い方の形をまとめて試す。 n10_search.py <候補の名前> <種類: 券種 | 購入率 | 組み合わせ | 選び分け>  … 結果は 試した方式.csv に全部残る。

線を決めるのは「作る」。どのレースを買うかの線（購入率）も「作る」の分布で決め、「選ぶ」にはその線をそのまま当てる。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import runs
import base
import common
import trial

FLOORS = {"単勝": (0.05, 0.1), "複勝": (0.2, 0.35), "枠連": (0.03, 0.06), "馬連": (0.03, 0.06), "馬単": (0.015, 0.03), "ワイド": (0.08, 0.15), "3連複": (0.015, 0.03), "3連単": (0.003, 0.006, 0.01)}
RATES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.0)


def top(table: pd.DataFrame, count: int, by: str = "ev") -> pd.DataFrame:
    """レースごとに上から ``count`` 点。"""
    order = table.sort_values(["race_id", by], ascending=[True, False], kind="stable")
    return order[order.groupby("race_id").cumcount() < count]


def single(table: pd.DataFrame, tag: str) -> None:
    for ticket, floors in FLOORS.items():
        part = table[table["ticket"] == ticket]
        for floor in floors:
            for low in (1.0, 1.1, 1.2, 1.35, 1.5):
                trial.record(f"{tag} {ticket} 確率{floor}以上・期待値{low}以上", part[(part["p"] >= floor) & (part["ev"] >= low)])


def by_rate(table: pd.DataFrame, tag: str) -> None:
    """レースの中のいちばん良い期待値の順に、買うレースの割合を変える（点数は券種ごとに上位の決まった数）。"""
    low, high = base.PERIODS[base.BANEI]["作る"]
    for ticket, points in (("単勝", 1), ("馬連", 3), ("馬単", 4), ("ワイド", 2), ("3連複", 5), ("3連単", 10)):
        part = table[(table["ticket"] == ticket) & (table["p"] >= FLOORS[ticket][0])]
        chosen = top(part, points)
        value = chosen.groupby("race_id")["ev"].transform("mean")
        dates = chosen.drop_duplicates("race_id").assign(v=chosen.groupby("race_id")["ev"].mean().reindex(chosen.drop_duplicates("race_id")["race_id"]).to_numpy())
        dev = dates[(dates["date"] >= low) & (dates["date"] < high)]["v"]
        for rate in RATES:
            edge = float(np.quantile(dev, 1 - rate)) if rate < 1 else -np.inf
            trial.record(f"{tag} {ticket}上位{points}点・購入率{rate:.0%}（平均期待値{edge:.2f}以上）", chosen[value >= edge])


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(runs.DATA / f"cand-{sys.argv[1]}.parquet")
    {"券種": single, "購入率": by_rate}[sys.argv[2]](table, sys.argv[1])


if __name__ == "__main__":
    main()
