"""買い目の形（券種の組み合わせと、レースの形ごとの切り替え）を比べ、全部を 試した方式.csv に残す。

    python c11_forms.py

選び方の決まり: 「作る」の期間で、確定オッズ（180 レース）の 95% の幅の下が高い形を候補にし、14 分前のオッズのある分（2022-12〜2024-06）と「選ぶ」の 14 分前で崩れないかを見る。
市場だけの確率で組んだ形を基準に必ず並べる。専用の予想を足した形は、作る・選ぶの両方で市場だけの同じ形を超えたときだけ採る。
賭け金は 1 点 100 円。出力は graded/試した方式.csv と graded/07-形の比べ.md。
"""

from __future__ import annotations

import pandas as pd

import g_common as g
from g_common import common

from c09_catalog import by_value, measure, settled_board, top

SIDES = {"市場だけ": ("pm", "ev_market"), "専用を足す": ("p", "ev")}


def pick(done: pd.DataFrame, ticket: str, count: int, side: str, line: float | None = None) -> pd.DataFrame:
    """券種 ``ticket`` を、確率の順（``line`` を渡せば、その確率以上で期待値の順）に ``count`` 点。"""
    p, ev = SIDES[side]
    table = done[done["ticket"] == ticket]
    return top(table, p, count) if line is None else by_value(table, line, count, p, ev)


def shapes(done: pd.DataFrame) -> pd.Series:
    """レースの形（その時刻の1番人気の単勝）: 断然 1.5 倍以下・本命 2.4 倍以下・接近。"""
    first = done[done["ticket"] == "単勝"].groupby("race_id")["price"].min()
    return pd.cut(first, [0, 1.55, 2.45, 999], labels=["断然", "本命", "接近"]).astype(str)


def switch(done: pd.DataFrame, plan: dict[str, pd.DataFrame]) -> pd.DataFrame:
    form = shapes(done)
    return pd.concat([bets[bets["race_id"].map(form) == name] for name, bets in plan.items()])


def forms(done: pd.DataFrame, side: str) -> dict[str, pd.DataFrame]:
    def one(ticket: str, count: int, line: float | None = None) -> pd.DataFrame:
        return pick(done, ticket, count, side, line)

    place, place_value, win = one("複勝", 1), one("複勝", 1, 0.5), one("単勝", 1)
    second = done[(done["ticket"] == "複勝")].merge(top(done[done["ticket"] == "単勝"], SIDES[side][0], 2).groupby("race_id").tail(1)[["race_id", "a"]], on=["race_id", "a"])
    return {
        "複勝1（確率）": place, "複勝1（期待値・確率50%以上）": place_value, "複勝2（期待値・確率50%以上）": one("複勝", 2, 0.5), "単勝1（確率）": win, "単勝1（期待値・確率20%以上）": one("単勝", 1, 0.2),
        "単勝1＋複勝1": pd.concat([win, place]), "ワイド1（確率）": one("ワイド", 1), "ワイド2（確率）": one("ワイド", 2), "ワイド3（確率）": one("ワイド", 3), "ワイド2（期待値・確率25%以上）": one("ワイド", 2, 0.25),
        "複勝1＋ワイド2": pd.concat([place_value, one("ワイド", 2)]), "馬連3（確率）": one("馬連", 3), "馬連3（期待値・確率5%以上）": one("馬連", 3, 0.05), "馬単2（期待値・確率3%以上）": one("馬単", 2, 0.03), "馬単4（確率）": one("馬単", 4),
        "3連複3（確率）": one("3連複", 3), "3連複5（確率）": one("3連複", 5), "3連単10（確率）": one("3連単", 10), "3連単10（期待値・確率2%以上）": one("3連単", 10, 0.02), "枠連3（期待値・確率6%以上）": one("枠連", 3, 0.06),
        "複勝1＋3連複3": pd.concat([place_value, one("3連複", 3)]), "単勝1＋馬連2＋3連複3": pd.concat([win, one("馬連", 2), one("3連複", 3)]),
        "形で切り替え（断然=2番手の複勝・本命=単勝1・接近=複勝の期待値）": switch(done, {"断然": second, "本命": win, "接近": place_value}),
        "形で切り替え（断然=3連複3・本命=複勝の期待値・接近=ワイド3）": switch(done, {"断然": one("3連複", 3), "本命": place_value, "接近": one("ワイド", 3)}),
    }


def main() -> None:
    common.lower_priority()
    rows = []
    for moment in ("確定", "14", "12"):
        done = settled_board(moment)
        for side in SIDES:
            for name, bets in forms(done, side).items():
                rows.append({"時刻": moment if moment == "確定" else f"K{moment}", "予想": side, **measure(name, bets)})
    table = pd.DataFrame(rows)
    catalogs = [pd.read_csv(g.DATA / f"catalog-{moment}.csv").assign(時刻=moment if moment == "確定" else f"K{moment}", 予想="一覧") for moment in ("確定", "14", "12")]
    whole = pd.concat([table, *catalogs], ignore_index=True)
    note = {"確定": "参考（買う時刻には見えないオッズ）", "K14": "主", "K12": "8分前に始める場合"}
    whole["ひとこと"] = whole["時刻"].map(note)
    whole.to_csv(g.OUT / "試した方式.csv", index=False, encoding="utf-8-sig")
    main_part = {key: part.set_index(["形", "予想"]) for key, part in table.groupby("時刻")}
    lines = ["# 買い目の形の比べ（全レースで買う。1点 100 円）", "", f"- 比べた形は {table['形'].nunique()} × 予想 2 種 × 時刻 3 つ。ほかに券種ごとの一覧が {len(catalogs[0])} 形。全部 試した方式.csv にある。", "- 「作る・確定」は 180 レースの参考。14 分前のオッズがあるのは、作るのうち一部（表の数）と選ぶの 78 レース。", ""]
    show = []
    for (name, side), row in main_part["確定"].sort_values("作る下", ascending=False).iterrows():
        live, later = main_part["K14"].loc[(name, side)], main_part["K12"].loc[(name, side)]
        show.append([name, side, f"{row.作る点数:.1f}", common.pct(row.作る的中), common.pct(row.作る回収), f"{row.作る下 * 100:.0f}〜{row.作る上 * 100:.0f}", common.pct(row.作る上位5除く), f"{common.pct(live.作る回収)}（{live.作るレース:.0f}）", common.pct(live.選ぶ的中), common.pct(live.選ぶ回収),
                     f"{live.選ぶ下 * 100:.0f}〜{live.選ぶ上 * 100:.0f}", common.pct(live.選ぶ上位5除く), common.pct(later.選ぶ回収)])
    lines.append(common.table(["形", "予想", "点数", "作る・確定 的中", "回収率", "幅", "上位5件除く", "作る・K14（レース）", "選ぶ・K14 的中", "回収率", "幅", "上位5件除く", "選ぶ・K12"], show))
    g.write(g.OUT / "07-形の比べ.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
