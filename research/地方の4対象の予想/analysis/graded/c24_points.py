"""券種 × 並べ方 × 点数（1・2・3・4・5・6・10・15・20 点）の成績を、4つの期間で比べる。

    python c24_points.py 14
    python c24_points.py 12

並べ方は docs/交流重賞の重点改善-先に決めたこと.md の 4 のとおり。どれも、買う時刻の単勝の売れ方だけで買う組が決まる。1 点 100 円。
組が n 点に足りないレースは、ある分だけ。その券種を売っていない・オッズが使えないレースは、決めた方式の複勝1点で埋める。
出力は graded/23-点数の比べ-<時刻>分前.md と data/points-<時刻>.csv。
"""

from __future__ import annotations

import sys

import pandas as pd

import g_common as g
import g_points as points
from c22_boards import PERIODS, Seen
from g_common import base, common

COUNTS = (1, 2, 3, 4, 5, 6, 10, 15, 20)
ORDERS = ("確率の順", "◎1着固定", "◎を2・3着へ", "◎軸", "中央だけ", "地方を1頭", "期待値の順")
FLOOR = 1 / 3          # 期待値の順で残す組: そのレースのその券種でいちばん当たりやすい組の、この割合以上の見込みがあるもの
ENOUGH = 25            # 当たりがこの数より少ない形は、偶然と区別できない


def lined(board: pd.DataFrame, ticket: str) -> dict[str, pd.DataFrame]:
    """1つの券種の、並べ方 → 番号（n）の付いた組の表。その券種に無い並べ方は入れない。"""
    table = board[board["ticket"] == ticket]
    framed, single = ticket in base.FRAME_TICKETS, ticket in ("単勝", "複勝")
    out = {"確率の順": points.ranked(table, "p")}
    if ticket in ("馬単", "枠単", "3連単"):
        out["◎1着固定"] = points.ranked(table[table["top_a"]], "p")
    if ticket in points.ORDERED:
        out["◎を2・3着へ"] = points.ranked(table[table["top_b"] | table["top_c"]], "p")
    if ticket in ("枠連", "馬連", "ワイド", "3連複"):
        out["◎軸"] = points.ranked(table[table["top_a"] | table["top_b"] | table["top_c"]], "p")
    if not framed:
        out["中央だけ"] = points.ranked(table[table["locals"] == 0], "p")
        one = (table["locals"] == 1) & (single | (ticket not in points.ORDERED) | ~table["local_a"])
        out["地方を1頭"] = points.ranked(table[one], "p")
    likely = table["p"] >= FLOOR * table.groupby("race_id")["p"].transform("max")
    out["期待値の順"] = points.ranked(table[likely].assign(value=table["p"] * table["price"]), "value")
    return out


def tried(board: pd.DataFrame, seen: Seen, now: pd.DataFrame) -> pd.DataFrame:
    """全部の形の成績（1行 = 券種・並べ方・点数・期間）。買い足した点だけの回収率も付ける。"""
    rows = []
    for ticket in base.TICKETS:
        for order, table in lined(board, ticket).items():
            before = 0
            for count in COUNTS:
                if table["n"].max() <= before:
                    break
                added = table[table["n"].between(before + 1, count)]
                for period, value in points.periods(table[table["n"] <= count], seen, now).items():
                    more = added[added["period"] == period]
                    rows.append({"券種": ticket, "並べ方": order, "買う点数": count, "期間": period, **value, "買い足した点の回収率": more["paid"].sum() / more["stake"].sum() if more["stake"].sum() else float("nan")})
                before = count
        print(ticket, len(rows), flush=True)
    return pd.DataFrame(rows)


def wide(table: pd.DataFrame, column: str) -> pd.DataFrame:
    return table.pivot(index=["券種", "並べ方", "買う点数"], columns="期間", values=column).reindex(columns=list(PERIODS))


def shape_rows(table: pd.DataFrame) -> list[list[object]]:
    rows = []
    for (order, count), part in table.groupby(["並べ方", "買う点数"], sort=False):
        by = {row["期間"]: row for row in part.to_dict("records")}
        rows.append([order, count, *[f"{common.pct(by[period]['的中率'], 0)}・{points.cell(by[period])}" for period in PERIODS], common.pct(by["作る"]["当たっても赤字"], 0), common.pct(by["作る"]["買い足した点の回収率"], 0)])
    return rows


def matrix(table: pd.DataFrame, order: str, column: str) -> list[str]:
    """券種 × 点数の表（1つの並べ方。欄は 作る／選ぶ／最後）。"""
    part = wide(table[table["並べ方"] == order], column)
    rows = []
    for ticket in base.TICKETS:
        cells = []
        for count in COUNTS:
            key = (ticket, order, count)
            cells.append("／".join("－" if value != value else f"{value * 100:.0f}" for value in part.loc[key, ["作る", "選ぶ", "最後"]]) if key in part.index else "")
        rows.append([ticket, *cells])
    return [common.table(["券種", *[f"{count}点" for count in COUNTS]], rows), ""]


def best_rows(table: pd.DataFrame) -> list[list[object]]:
    """先に決めた決め方（作るの、上位5件を除いた回収率の順。当たり 25 レース以上・前で払戻率以上）での上から 15。"""
    keys = ["券種", "並べ方", "買う点数"]
    whole = {name: wide(table, name) for name in ("回収率", "上位5件除き", "当たり", "的中率", "下", "上")}
    made = whole["上位5件除き"]["作る"][whole["当たり"]["作る"] >= ENOUGH].sort_values(ascending=False)
    rows = []
    for key in made.index:
        early = whole["回収率"].loc[key, "前"]
        if early < points.RATE[key[0]]:
            continue
        rows.append([*key, *[f"{common.pct(whole['回収率'].loc[key, period])}（除き{whole['上位5件除き'].loc[key, period] * 100:.0f}）" for period in PERIODS], common.pct(whole["的中率"].loc[key, "作る"], 0), f"{min(whole['回収率'].loc[key, ['作る', '選ぶ', '最後']]) * 100:.1f}%"])
    return [[*row] for row in rows[:15]] if keys else []


def page(table: pd.DataFrame, now: dict[str, dict[str, float]], moment: str) -> list[str]:
    shapes = table.groupby(["券種", "並べ方", "買う点数"]).ngroups
    returned = wide(table, "回収率")[["作る", "選ぶ", "最後"]]
    over, near = int((returned > 1).all(axis=1).sum()), int((returned > 0.9).all(axis=1).sum())
    lines = [f"# 券種・並べ方・点数の比べ（発走 {moment} 分前）", "", f"- 試した形は {shapes}。どの形も全レースで買う（1点 100 円。買えないレースは決めた方式の複勝1点で埋める）。どの期間も、もう見た期間。「前」は確定の単勝で選んだ参考。",
             f"- 作る・選ぶ・最後の3つとも 100% を超えた形は {over}、3つとも 90% を超えた形は {near}。", f"- 決めた方式（複勝1点）: {' ／ '.join(f'{period} 的中 {common.pct(value["的中率"])}・{points.cell(value)}' for period, value in now.items())}", "",
             "## 点数を増やすと回収率はどうなるか（確率の順。欄は 作る／選ぶ／最後 の回収率 %）", "", *matrix(table, "確率の順", "回収率"), "## 買い足した点だけの回収率（確率の順。前の列の点数から増やした分だけ。作る／選ぶ／最後）", "", *matrix(table, "確率の順", "買い足した点の回収率"),
             "## 当たっても赤字になる割合（確率の順。当たったレースのうち、払戻が買った額より少ない割合 %。作る／選ぶ／最後）", "", *matrix(table, "確率の順", "当たっても赤字"), "## 的中率（確率の順。作る／選ぶ／最後）", "", *matrix(table, "確率の順", "的中率"),
             "## 先に決めた決め方での上から 15", "", f"- 「作る」の、払戻の上位5件を除いた回収率の高い順。当たりが {ENOUGH} レースより少ない形と、「前」で券種の払戻率を下回る形は外した。", "",
             common.table(["券種", "並べ方", "点数", *PERIODS, "作るの的中率", "作る・選ぶ・最後のいちばん悪い回収率"], best_rows(table)), ""]
    for ticket in base.TICKETS:
        lines += [f"## {ticket}", "", "欄は 的中率・回収率（95%の幅・払戻の上位5件を除いた回収率）。", "", common.table(["並べ方", "点数", *PERIODS, "当たっても赤字（作る）", "買い足した点の回収率（作る）"], shape_rows(table[table["券種"] == ticket])), ""]
    return lines


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    seen = Seen.read(moment)
    now = points.current(seen, moment)
    table = tried(points.marked(seen), seen, now)
    table.to_csv(g.DATA / f"points-{moment}.csv", index=False, encoding="utf-8-sig")
    lines = page(table, points.periods(now, seen, now), moment)
    g.write(g.OUT / f"23-点数の比べ-{moment}分前.md", lines)
    print("\n".join(lines[:80]))


if __name__ == "__main__":
    main()
