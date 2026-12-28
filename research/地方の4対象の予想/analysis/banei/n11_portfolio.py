"""券種の組み合わせと、レースごとに券種を選ぶ形。 n11_portfolio.py <候補の名前>

1レースの点数に上限を置き、どの券種も「確率の下限・期待値の下限」で拾う。形は「作る」で比べ、「選ぶ」は並べて見るだけ。
"""

from __future__ import annotations

import sys

import pandas as pd

import runs
import common
import trial

FLOOR = {"単勝": 0.05, "枠連": 0.05, "馬連": 0.05, "馬単": 0.03, "ワイド": 0.10, "3連複": 0.03, "3連単": 0.01}


def picked(table: pd.DataFrame, plan: dict[str, tuple[float, float, int]]) -> pd.DataFrame:
    """``plan``: 券種 → (確率の下限, 期待値の下限, 1レースの点数の上限)。券種ごとに期待値の高い順。"""
    parts = []
    for ticket, (floor, line, most) in plan.items():
        part = table[(table["ticket"] == ticket) & (table["p"] >= floor) & (table["ev"] >= line)].sort_values(["race_id", "ev"], ascending=[True, False], kind="stable")
        parts.append(part[part.groupby("race_id").cumcount() < most])
    return pd.concat(parts, ignore_index=True)


def even(bets: pd.DataFrame, budget: int = 1000) -> pd.DataFrame:
    """1レースの予算を、券種に等しく分け、券種の中では点数で割る（端数のまま。考え方の比べ用）。"""
    kinds = bets.groupby("race_id")["ticket"].transform("nunique")
    points = bets.groupby(["race_id", "ticket"])["ev"].transform("size")
    return bets.assign(stake=budget / kinds / points)


def best_kind(table: pd.DataFrame, plan: dict[str, tuple[float, float, int]]) -> pd.DataFrame:
    """レースごとに1つの券種だけを買う: 条件に入った買い目の「確率 ×（期待値 − 1）」の合計がいちばん大きい券種。"""
    bets = picked(table, plan)
    gain = (bets["p"] / bets["p"].groupby([bets["race_id"], bets["ticket"]]).transform("sum") * (bets["ev"] - 1)).groupby([bets["race_id"], bets["ticket"]]).transform("sum")
    best = gain.groupby(bets["race_id"]).transform("max")
    return bets[gain == best]


def main() -> None:
    common.lower_priority()
    name = sys.argv[1]
    table = pd.read_parquet(runs.DATA / f"cand-{name}.parquet")
    table = table[table["ev"] >= 1.0]
    for line in (1.1, 1.2, 1.3):
        for most in (3, 5, 10):
            for ticket in ("馬連", "ワイド", "3連複", "3連単", "馬単"):
                trial.record(f"{name} {ticket} 期待値{line}以上・{most}点まで", picked(table, {ticket: (FLOOR[ticket], line, most)}))
    for line in (1.1, 1.2, 1.3):
        for label, kinds in (("3連複＋3連単", {"3連複": 5, "3連単": 10}), ("ワイド＋3連複", {"ワイド": 3, "3連複": 5}), ("馬連＋3連複", {"馬連": 3, "3連複": 5}), ("馬単＋3連単", {"馬単": 4, "3連単": 8}), ("単勝＋馬単＋3連単", {"単勝": 1, "馬単": 3, "3連単": 6}),
                             ("ワイド＋3連複＋3連単", {"ワイド": 2, "3連複": 4, "3連単": 6}), ("7券種", {"単勝": 1, "枠連": 1, "馬連": 2, "馬単": 2, "ワイド": 2, "3連複": 3, "3連単": 5})):
            plan = {ticket: (FLOOR[ticket], line, most) for ticket, most in kinds.items()}
            bets = picked(table, plan)
            trial.record(f"{name} 組 {label} 期待値{line}以上・均等", bets)
            trial.record(f"{name} 組 {label} 期待値{line}以上・券種に等分", even(bets))
            trial.record(f"{name} 選 {label} 期待値{line}以上・1券種だけ", best_kind(table, plan))


if __name__ == "__main__":
    main()
