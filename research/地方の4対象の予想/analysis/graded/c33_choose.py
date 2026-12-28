"""ここまでに数えた全部の形を1つの表に並べ、先に決めた決め方で、並行記録に載せる案を選ぶ。

    python c33_choose.py          # 先に c24・c25・c27 を 14 と 12 で流しておく

決め方（docs/交流重賞の重点改善-先に決めたこと.md）: 「作る」で当たり 25 レース以上・「前」の回収率が券種の払戻率以上の形を、「作る」の上位5件を除いた回収率の高い順に見て、当たり方（券種）の違うものを3つまで。
出力は graded/31-案の決め方.md。
"""

from __future__ import annotations

import pandas as pd

import g_common as g
import g_points as points
from c22_boards import PERIODS
from c24_points import ENOUGH
from g_common import common

LATER = list(PERIODS[1:])
SOURCES = (("売れ方だけの確率", "points"), ("型を入れた確率", "typed-points"))
SHOWN, WANTED = 20, 3


def shapes(moment: str) -> pd.DataFrame:
    """全部の形の成績（1行 = 形・期間）。"""
    parts = []
    for title, name in SOURCES:
        table = pd.read_csv(g.DATA / f"{name}-{moment}.csv")
        parts.append(table.assign(形=title + "・" + table["券種"] + "・" + table["並べ方"] + "・" + table["買う点数"].astype(str) + "点", 率=table["券種"].map(points.RATE)))
    mixed = pd.read_csv(g.DATA / f"shapes-{moment}.csv")
    parts.append(mixed.assign(形="型に合わせた形・" + mixed["形"], 券種="型に合わせた形"))
    return pd.concat(parts, ignore_index=True)


def wide(table: pd.DataFrame, column: str) -> pd.DataFrame:
    return table.pivot(index="形", columns="期間", values=column)


def ordered(table: pd.DataFrame) -> pd.DataFrame:
    """決め方で残った形を、上から並べたもの（1行 = 形）。"""
    back, left, hits = wide(table, "回収率"), wide(table, "上位5件除き"), wide(table, "当たり")
    info = table.drop_duplicates("形").set_index("形")
    kept = (hits["作る"] >= ENOUGH) & (back["前"] >= info["率"].reindex(back.index))
    out = pd.DataFrame({"券種": info["券種"].reindex(back.index), "除き": left["作る"]})[kept].sort_values("除き", ascending=False, kind="stable")
    first = ~out.duplicated("券種")
    return out.assign(案=first & (first.cumsum() <= WANTED))


def cells(table: pd.DataFrame, names: list[str]) -> dict[str, list[str]]:
    back, left, rate = wide(table, "回収率"), wide(table, "上位5件除き"), wide(table, "的中率")
    return {name: [f"{common.pct(rate.loc[name, period], 0)}・{common.pct(back.loc[name, period])}（{left.loc[name, period] * 100:.0f}）" for period in PERIODS] for name in names}


def counts(table: pd.DataFrame) -> str:
    back = wide(table, "回収率")[LATER]
    return f"{len(back)} 形のうち、作る・選ぶ・最後の3つとも 100% を超えた形は {int((back > 1).all(axis=1).sum())}、3つとも 90% を超えた形は {int((back > 0.9).all(axis=1).sum())}"


def main() -> None:
    common.lower_priority()
    main_time, late = shapes("14"), shapes("12")
    table = ordered(main_time)
    top, worst = list(table.index[:SHOWN]), wide(main_time, "回収率")[LATER].min(axis=1).sort_values(ascending=False)
    chosen = list(table.index[table["案"]])
    show, show_late = cells(main_time, list(dict.fromkeys([*top, *chosen, *worst.index[:10]]))), cells(late, chosen)
    lines = ["# 並行記録に載せる案の決め方", "", "- どの形も全レースで買う（1点 100 円）。欄は 的中率・回収率（払戻の上位5件を除いた回収率）。どの期間も、もう見た期間。「前」は確定の単勝で選んだ参考。",
             f"- 発走 14 分前: {counts(main_time)}。", f"- 発走 12 分前: {counts(late)}。", f"- 決め方で残ったのは {len(table)} 形。いちばん上から見て、券種の違うものを {WANTED} つ取った。", "",
             "## 決め方の順で上から 20", "", common.table(["順", "形", *PERIODS, "案"], [[at, name, *show[name], "○" if name in chosen else ""] for at, name in enumerate(top, 1)]), "",
             "## 選んだ案", "", common.table(["順", "形", *PERIODS], [[list(table.index).index(name) + 1, name, *show[name]] for name in chosen]), "", "発走 12 分前（決めるのには使っていない）:", "", common.table(["形", *PERIODS], [[name, *show_late[name]] for name in chosen]), "",
             "## 参考: 3つの期間のうち、いちばん悪い回収率が高い順（選ぶのには使っていない。結果を見た並べ方なので、良く見えすぎる）", "", common.table(["形", "いちばん悪い期間", *PERIODS], [[name, common.pct(worst[name]), *show[name]] for name in worst.index[:10]]), ""]
    g.write(g.OUT / "31-案の決め方.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
