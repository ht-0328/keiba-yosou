"""的中率が高いのに回収率が 100% に届かない原因を数える（利用者の 12 項目のうち、払戻の中身・点数・低配当・券種・押さえ・少点数）。

    python c30_causes.py 14          # 先に c24_points.py 14 が要る

決めごとは docs/交流重賞の重点改善-先に決めたこと.md の 3。出力は graded/29-原因の分析-払戻と点数.md。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import g_common as g
import g_points as points
from c22_boards import PERIODS, Seen
from c24_points import COUNTS
from g_common import base, common

BACKS = (100, 110, 120, 130, 140, 150)
FLOORS = (1.0, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0)
STEP = 10          # 払戻は 10 円未満を切り捨てる
LATER = PERIODS[1:]


def back_rows(now: pd.DataFrame, seen: Seen) -> list[list[object]]:
    """決めた方式の、払戻ごとの本数。"""
    period = now["race_id"].map(seen.races.set_index("race_id")["period"])
    rows = [["外れ（0円）", "－", *[int((now.loc[period == name, "paid"] == 0).sum()) for name in PERIODS]]]
    for at, back in enumerate(BACKS):
        low, high = back, BACKS[at + 1] if at + 1 < len(BACKS) else np.inf
        name = f"{back}円" + ("（元返し）" if back == 100 else "") if np.isfinite(high) else f"{back}円以上"
        rows.append([name, f"{100 / back * 100:.0f}%" + ("" if np.isfinite(high) else "以下"), *[int(((now["payout"] >= low) & (now["payout"] < high) & (period == one)).sum()) for one in PERIODS]])
    return rows


def need_rows(now: pd.DataFrame, seen: Seen) -> list[list[object]]:
    """元を取るのに要る平均の払戻と、実際の平均。切り捨てで消えた分の見積もりも出す。"""
    period, rows = now["race_id"].map(seen.races.set_index("race_id")["period"]), []
    for name in PERIODS:
        part = now[(period == name) & (now["stake"] > 0)]
        hit = part[part["paid"] > 0]
        rate = len(hit) / len(part)
        lost = len(hit) * STEP / 2 / part["stake"].sum()          # 切り捨てた端数は 0〜9 円に均等に散ると見る
        rows.append([name, len(part), common.pct(rate), f"{100 / rate:.0f}円", f"{hit['payout'].mean():.0f}円", f"{hit['payout'].median():.0f}円", common.pct((hit["payout"] <= 110).mean(), 0), common.pct(part["paid"].sum() / part["stake"].sum()), f"約{lost * 100:.0f}ポイント"])
    return rows


def low_rows(now: pd.DataFrame, seen: Seen) -> list[list[object]]:
    """買う時刻に見えていた複勝の下限ごとの、決めた方式の成績。"""
    place = seen.board[seen.board["ticket"] == "複勝"][["race_id", "a", "seen", "period"]]
    table, rows = now.merge(place, on=["race_id", "a"]), []
    for low, high in ((1.0, 1.05), (1.05, 1.15), (1.15, 1.25), (1.25, 1.45), (1.45, 99.0)):
        cells = []
        for period in LATER:
            part = table[(table["period"] == period) & (table["seen"] >= low) & (table["seen"] < high)]
            cells.append("－" if not len(part) else f"{len(part)}回・的中{common.pct((part['paid'] > 0).mean(), 0)}・回収{common.pct(part['paid'].sum() / part['stake'].sum(), 0)}")
        rows.append([f"{low + 0.05 if low > 1 else 1.0:.1f}倍" if high < 1.3 else "1.3〜1.4倍" if high < 2 else "1.5倍以上", *cells])
    return rows


def floor_shapes(board: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """低い配当の複勝を避ける形: 買う時刻の複勝の下限が ``FLOORS`` 以上の馬の中で、当たる見込みがいちばん高い馬。"""
    place = board[board["ticket"] == "複勝"]
    out = {}
    for floor in FLOORS:
        table = points.ranked(place[place["price"] >= floor - 1e-9], "p")
        out[f"下限 {floor:.1f} 倍以上"] = table[table["n"] == 1]
    return out


def added(board: pd.DataFrame, now: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """決めた方式に足す「押さえ」の候補（足した1点だけの成績を見る）。どれも、いちばん当たりやすい組。"""
    out = {}
    for ticket in base.TICKETS:
        table = board[board["ticket"] == ticket]
        if ticket == "複勝":
            table = table.merge(now[["race_id", "a"]].assign(mine=True), on=["race_id", "a"], how="left")
            table = table[table["mine"].isna()]
        ranked = points.ranked(table, "p")
        out[f"{ticket}（いちばん当たりやすい1点）" if ticket != "複勝" else "複勝（もう1頭）"] = ranked[ranked["n"] == 1]
    return out


def shape_table(shapes: dict[str, pd.DataFrame], seen: Seen, now: pd.DataFrame, alone: bool) -> list[list[object]]:
    """形ごとの成績。``alone`` なら、足した点だけ（埋めない）の回収率。"""
    rows = []
    for name, bets in shapes.items():
        if alone:
            cells = []
            for period in PERIODS:
                part = bets[bets["period"] == period]
                cells.append("－" if not part["stake"].sum() else f"的中{common.pct((part['paid'] > 0).mean(), 0)}・回収{common.pct(part['paid'].sum() / part['stake'].sum())}（{len(part)}）")
            rows.append([name, *cells])
            continue
        found = points.periods(bets, seen, now)
        rows.append([name, *[f"{common.pct(found[period]['的中率'], 0)}・{points.cell(found[period])}" for period in PERIODS], common.pct(min(found[period]["回収率"] for period in LATER))])
    return rows


def step_rows(table: pd.DataFrame) -> tuple[list[list[object]], int, int]:
    """買い足した点だけの回収率（確率の順）。3つの期間とも 100% を超えた欄の数も返す。"""
    part = table[table["並べ方"] == "確率の順"].pivot(index=["券種", "買う点数"], columns="期間", values="買い足した点の回収率")
    good = (part[list(LATER)] > 1).all(axis=1)
    rows = []
    for ticket in base.TICKETS:
        cells = ["／".join("－" if value != value else f"{value * 100:.0f}" for value in part.loc[(ticket, count), list(LATER)]) if (ticket, count) in part.index else "" for count in COUNTS]
        rows.append([ticket, *cells])
    return rows, int(good.sum()), len(part)


def group_rows(table: pd.DataFrame) -> list[list[object]]:
    """少ない点数・中くらい・多い点数の、回収率の平均（確率の順。3つの期間の単純な平均）。"""
    part = table[(table["並べ方"] == "確率の順") & table["期間"].isin(LATER)].copy()
    part["組"] = pd.cut(part["買う点数"], [0, 3, 6, 20], labels=["1〜3点", "4〜6点", "10〜20点"])
    mean = part.groupby(["券種", "組"], observed=False)["回収率"].mean().unstack()
    worst = part.groupby(["券種", "組"], observed=False)["回収率"].min().unstack()
    return [[ticket, *[f"{mean.loc[ticket, name] * 100:.0f}%（最低{worst.loc[ticket, name] * 100:.0f}）" for name in mean.columns]] for ticket in base.TICKETS]


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    seen = Seen.read(moment)
    now, table = points.current(seen, moment), pd.read_csv(g.DATA / f"points-{moment}.csv")
    steps, good, cells = step_rows(table)
    lines = [f"# 原因の分析 1: 払戻の中身・点数・低配当・押さえ（発走 {moment} 分前）", "", "- もとの対象（競走格 A・B・C）だけ。どの期間も、もう見た期間。「前」は確定の単勝で選んだ参考。", "",
             "## 決めた方式（複勝1点）の払戻の内訳（本数）", "", common.table(["払戻", "この払戻だけで元を取るのに要る的中率", *PERIODS], back_rows(now, seen)), "",
             "## 元を取るのに足りない分", "", common.table(["期間", "買ったレース", "的中率", "元を取るのに要る払戻の平均", "実際の平均", "実際の真ん中", "当たりのうち 100〜110 円", "回収率", "10円未満の切り捨てで消えた分（見積もり）"], need_rows(now, seen)), "",
             "## 買う時刻に見えていた複勝の下限ごと（決めた方式）", "", common.table(["複勝の下限", *LATER], low_rows(now, seen)), "",
             "## 低い配当の複勝を避けると（下限がこの倍率以上の馬の中で、当たる見込みがいちばん高い馬の複勝1点）", "", common.table(["形", *PERIODS, "いちばん悪い期間"], shape_table(floor_shapes(seen.board), seen, now, False)), "",
             "## 決めた方式に「押さえ」を1点足したときの、足した点だけの成績", "", common.table(["足す1点", *PERIODS], shape_table(added(seen.board, now), seen, now, True)), "",
             "## 買い足した点だけの回収率（確率の順。作る／選ぶ／最後）", "", f"- {cells} の欄のうち、3つの期間とも 100% を超えたのは {good}。", "", common.table(["券種", *[f"{count}点" for count in COUNTS]], steps), "",
             "## 点数の少なさと回収率（確率の順。3つの期間の平均と、いちばん悪い値）", "", common.table(["券種", "1〜3点", "4〜6点", "10〜20点"], group_rows(table)), ""]
    g.write(g.OUT / "29-原因の分析-払戻と点数.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
