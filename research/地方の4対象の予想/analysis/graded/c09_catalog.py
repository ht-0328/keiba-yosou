"""券種ごと・点数ごとの買い方の一覧を、同じ物差しで数える（全レースで買う）。

    python c09_catalog.py 確定|14|12

形は2つだけ: 「当たる確率の高い順に n 点」と「当たる確率が線より高い組の中で、期待値の高い順に n 点」。どちらも、市場だけの確率（基準）と、専用の予想を足した確率で数える。
どれも、線を満たす組が無いレースでは、確率のいちばん高い組を買う（全レースで買う）。出力は graded/data/catalog-<時刻>.csv。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import g_common as g
from g_common import base, common

import money

POINTS = {"単勝": (1, 2), "複勝": (1, 2), "枠連": (1, 2, 3), "枠単": (1, 2, 4), "馬連": (1, 2, 3, 5), "馬単": (1, 2, 4, 6), "ワイド": (1, 2, 3), "3連複": (1, 2, 3, 5, 8), "3連単": (1, 3, 6, 10, 20)}
#: 期待値で選ぶときの、当たる確率の線（これより低い組は選ばない）。
LINES = {"単勝": (0.12, 0.2), "複勝": (0.35, 0.5), "枠連": (0.06, 0.1), "枠単": (0.04, 0.07), "馬連": (0.05, 0.1), "馬単": (0.03, 0.06), "ワイド": (0.15, 0.25), "3連複": (0.03, 0.06), "3連単": (0.01, 0.02)}


def settled_board(moment: str, tag: str = "") -> pd.DataFrame:
    """盤の全部の組を 100 円ずつ買ったものとして精算した表（買い方の数え上げは、この行を選ぶだけになる）。"""
    path = g.DATA / f"settled-{moment}{tag}.parquet"
    source = g.DATA / f"board-{moment}{tag}.parquet"
    if not g.stale(path, source):
        return pd.read_parquet(path)
    table = pd.read_parquet(source)
    done = money.settle(table.assign(stake=100), money.Book.read())
    done["ev"], done["ev_market"] = done["p"] * done["price"], done["pm"] * done["price"]
    done.to_parquet(path, index=False)
    return done


def top(table: pd.DataFrame, column: str, count: int) -> pd.DataFrame:
    return table.sort_values(["race_id", column, "a", "b", "c"], ascending=[True, False, True, True, True]).groupby("race_id").head(count)


def by_value(table: pd.DataFrame, line: float, count: int, p: str = "p", ev: str = "ev") -> pd.DataFrame:
    chosen = top(table[table[p] >= line], ev, count)
    rest = table[~table["race_id"].isin(set(chosen["race_id"]))]
    return pd.concat([chosen, top(rest, p, 1)])


def measure(name: str, bets: pd.DataFrame) -> dict[str, object]:
    line: dict[str, object] = {"形": name}
    for period, first, end in (("作る", "20200101", "20240701"), ("選ぶ", "20240701", "20260401")):
        part = bets[bets["race_id"].str[:8].between(first, end, inclusive="left")]
        races = part.groupby("race_id")[["paid", "stake"]].sum()
        if not len(races):
            continue
        low, high = g.boot_rate(races["paid"].to_numpy(), races["stake"].to_numpy(), 2000)
        kept = races["paid"].sum() - part["paid"].nlargest(5).sum()
        line.update({f"{period}レース": len(races), f"{period}点数": len(part) / len(races), f"{period}的中": (races["paid"] > 0).mean(), f"{period}回収": races["paid"].sum() / races["stake"].sum(), f"{period}下": low, f"{period}上": high,
                     f"{period}上位5除く": kept / races["stake"].sum()})
    return line


def catalog(done: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticket in base.TICKETS:
        table = done[done["ticket"] == ticket]
        for count in POINTS[ticket]:
            rows += [measure(f"{ticket} 市場だけ・確率の順 {count}点", top(table, "pm", count)), measure(f"{ticket} 専用を足す・確率の順 {count}点", top(table, "p", count))]
            for line in LINES[ticket]:
                rows += [measure(f"{ticket} 市場だけ・期待値の順（{line:.0%} 以上）{count}点", by_value(table, line, count, "pm", "ev_market")), measure(f"{ticket} 専用を足す・期待値の順（{line:.0%} 以上）{count}点", by_value(table, line, count))]
    return pd.DataFrame(rows)


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    done = settled_board(moment)
    found = catalog(done)
    found.to_csv(g.DATA / f"catalog-{moment}.csv", index=False, encoding="utf-8-sig")
    shown = found.copy()
    for name in shown.columns[1:]:
        shown[name] = shown[name].round(1) if "点数" in name or "レース" in name else (shown[name] * 100).round(0)
    print(shown.to_string())


if __name__ == "__main__":
    main()
