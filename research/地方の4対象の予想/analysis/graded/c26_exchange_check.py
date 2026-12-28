"""「中央の馬の中の4番手は売れ残る」を、対象の外のレース（中央の馬が4頭以上出た条件交流・準重賞・特別）で確かめる。

    python c26_exchange_check.py

合否の決まりは docs/交流重賞の重点改善-先に決めたこと.md（数える前に書いた）。確定の単勝と実際の払戻。出力は graded/25-売れ残りの確かめ-条件交流.md。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import g_common as g
from g_common import base, common

import targets

COLUMNS = ["race_id", "race_date", "venue_code", "grade_code", "distance_m", "horse_no", "affiliation", "win_odds", "ran", "finish", "win_payout", "place_payout"]
FEWEST, LINE, PAYBACK = 4, 2.0, 0.80
SPANS = (("2016〜2019", "2016", "2019"), ("2020〜2022", "2020", "2022"), ("2023〜2026", "2023", "2026"))


def rows(fewest: int = FEWEST) -> pd.DataFrame:
    """対象の外の、中央の馬が ``fewest`` 頭以上走ったレースの馬（m = 勝つ見込み・rank = 人気・side = 中央の中／地方の中の人気の順）。"""
    table = pd.read_parquet(common.FACTS, columns=COLUMNS)
    table = table[table["venue_code"].astype(str).between("30", "61") & (table["race_date"] >= "2016-01-01") & table["ran"] & (table["win_odds"] > 0)].copy()
    table["is_jra"] = table["affiliation"].isin(g.JRA_SIDE)
    jra = table.groupby("race_id")["is_jra"].transform("sum")
    stakes = table["grade_code"].isin([*targets.EXCHANGE_GRADES, *targets.STAKES_GRADES])
    table = table[(jra >= fewest) & ~stakes]
    table = table[table.groupby("race_id")["finish"].transform("min") == 1].sort_values(["race_id", "horse_no"])
    share = 1 / table["win_odds"]
    table["m"] = share / share.groupby(table["race_id"]).transform("sum")
    table["rank"] = table.groupby("race_id")["m"].rank(ascending=False, method="first").astype(int)
    table["side"] = table.groupby(["race_id", "is_jra"])["m"].rank(ascending=False, method="first").astype(int)
    table["win_paid"] = np.where(table["finish"] == 1, table["win_payout"].fillna(0), 0.0)
    table["place_paid"] = table["place_payout"].fillna(0.0)
    return table


def gap(part: pd.DataFrame) -> tuple[float, float]:
    """（実際の勝ち数 ÷ 見込み, 差 ÷ 標準誤差）。"""
    won, hoped = (part["finish"] == 1).sum(), part["m"].sum()
    return won / hoped, (won - hoped) / np.sqrt((part["m"] * (1 - part["m"])).sum())


def cells(part: pd.DataFrame) -> list[object]:
    ratio, z = gap(part)
    low, high = g.boot_rate(part["win_paid"].to_numpy(), np.full(len(part), 100.0))
    spans = [part[part["race_date"].str[:4].between(first, last)] for _, first, last in SPANS]
    return [f"{len(part):,}", f"{ratio:.2f}（{z:+.1f}）", common.pct(part["win_paid"].mean() / 100), f"{low * 100:.0f}〜{high * 100:.0f}", common.pct((part["win_paid"].sum() - part["win_paid"].nlargest(5).sum()) / (100 * len(part))), common.pct(part["place_paid"].mean() / 100),
            *[f"{common.pct(some['win_paid'].mean() / 100, 0)}（{gap(some)[0]:.2f}）" for some in spans]]


def main() -> None:
    common.lower_priority()
    table = rows()
    jra, local = table[table["is_jra"]], table[~table["is_jra"]]
    shown = [["中央", f"中央の中で {side} 番手", *cells(jra[jra["side"] == side])] for side in range(1, 7)]
    shown += [["地方", f"地方の中で {side} 番手", *cells(local[local["side"] == side])] for side in range(1, 4)] + [["地方", "9番人気以下", *cells(local[local["rank"] >= 9])]]
    fourth, first = jra[jra["side"] == 4], jra[jra["side"] == 1]
    (ratio, z), back, top = gap(fourth), fourth["win_paid"].mean() / 100, first["win_paid"].mean() / 100
    same = ratio > 1 and z >= LINE and back > PAYBACK and back > top
    lines = ["# 売れ残り（中央の4番手）の確かめ: 対象の外のレース", "", f"- {table['race_date'].min()}〜{table['race_date'].max()}、中央の馬が {FEWEST} 頭以上走った条件交流・準重賞・特別 {table['race_id'].nunique():,} レース。確定の単勝。", "- 交流重賞で見つけた傾向を、まだ見ていないレースで確かめたもの。決まりは数える前に書いた。",
             f"- 中央の4番手: 実際 ÷ 見込み {ratio:.2f}（差は標準誤差の {z:+.1f} 倍）・単勝の回収率 {common.pct(back)}（中央の1番手は {common.pct(top)}）。**{'同じ向き' if same else '同じ向きとは言えない（交流重賞だけの偶然かもしれない）'}**", "",
             common.table(["馬", "区切り", "頭数", "実際 ÷ 見込み（標準誤差の何倍）", "単勝の回収率", "95%の幅", "上位5件除き", "複勝の回収率", *[f"単勝 {name}（÷ 見込み）" for name, _, _ in SPANS]], shown), ""]
    g.write(g.OUT / "25-売れ残りの確かめ-条件交流.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
