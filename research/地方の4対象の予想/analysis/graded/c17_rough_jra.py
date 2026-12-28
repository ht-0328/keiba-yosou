"""仮説「荒れやすいレースでは、4〜5番人気の単勝が1番人気より良い」を、中央のダートのオープン・重賞で確かめる（続きの研究の、イの独立した確かめ）。

    python c17_rough_jra.py

区切り（0.303）と人気の帯（4〜5番人気）は、交流重賞で見つけたものから動かさない。中央は確定オッズだけ。合否の決まりは docs/交流重賞の続きの研究-先に決めたこと.md。
出力は graded/14-荒れやすいレースの確かめ-中央.md。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import g_common as g
from g_common import base, common

LINE = 0.303
OPEN = (6, 10)          # オープン・リステッド・G3・G2・G1
BANDS = (("1番人気", 1, 1), ("2〜3番人気", 2, 3), ("4〜5番人気", 4, 5), ("6〜8番人気", 6, 8))


def rows() -> pd.DataFrame:
    table = pd.read_parquet(g.JRA_FACTS, columns=["race_id", "race_date", "surface", "class_order", "horse_no", "win_odds", "ran", "finish", "win_payout"])
    table = table[table["surface"].str.contains("ダ") & table["class_order"].between(*OPEN) & (table["race_date"] < base.FINAL_FROM) & table["ran"] & (table["win_odds"] > 0)].copy()
    table = table[table.groupby("race_id")["finish"].transform("min") == 1].sort_values(["race_id", "horse_no"])
    table["rank"] = table.groupby("race_id")["win_odds"].rank(method="first").astype(int)
    share = 1 / table["win_odds"]
    table["chance"] = (share * (table["rank"] >= 4)).groupby(table["race_id"]).transform("sum") / share.groupby(table["race_id"]).transform("sum")
    table["paid"] = np.where(table["finish"] == 1, table["win_payout"].fillna(table["win_odds"] * 100), 0.0)          # 100 円あたり
    table["year"] = table["race_date"].str[:4]
    return table


def cells(part: pd.DataFrame) -> list[object]:
    races = part.groupby("race_id")["paid"].agg(["sum", "size"])
    low, high = g.boot_rate(races["sum"].to_numpy(), races["size"].to_numpy() * 100)
    kept = part["paid"].sum() - part["paid"].nlargest(5).sum()
    return [part["race_id"].nunique(), len(part), common.pct((part["paid"] > 0).mean()), common.pct(part["paid"].sum() / (100 * len(part))), f"{low * 100:.0f}〜{high * 100:.0f}", common.pct(kept / (100 * len(part)))]


def main() -> None:
    common.lower_priority()
    table = rows()
    whole = [[name, title, *cells(part[part["rank"].between(low, high)])] for name, part in ((f"{LINE} 以上", table[table["chance"] >= LINE]), (f"{LINE} より下", table[table["chance"] < LINE])) for title, low, high in BANDS]
    rough, years, won = table[table["chance"] >= LINE], [], 0
    for year, part in rough.groupby("year"):
        first, middle = [part.loc[part["rank"].between(low, high), "paid"].mean() / 100 for low, high in ((1, 1), (4, 5))]
        won += middle > first
        years.append([year, part["race_id"].nunique(), common.pct(first), common.pct(middle), "○" if middle > first else "×"])
    first, middle = [rough.loc[rough["rank"].between(low, high), "paid"].mean() / 100 for low, high in ((1, 1), (4, 5))]
    same = middle > first and won > len(years) / 2
    lines = ["# 荒れやすいレースの4〜5番人気: 中央のダートのオープン・重賞での確かめ", "", f"- {table['race_date'].min()}〜{table['race_date'].max()}、{table['race_id'].nunique():,} レース。うち見込みが {LINE} 以上は {rough['race_id'].nunique():,} レース。確定オッズ。",
             f"- 4〜5番人気 {common.pct(middle)}・1番人気 {common.pct(first)}。4〜5番人気が上の年は {won} / {len(years)}。**{'同じ向き（候補に残す）' if same else '同じ向きとは言えない（候補から外す）'}**", "",
             common.table(["見込み", "単勝を買う馬", "レース", "点", "的中率", "回収率", "幅", "上位5件除く"], whole), "", f"## 年ごと（見込み {LINE} 以上）", "", common.table(["年", "レース", "1番人気", "4〜5番人気", "4〜5番人気が上"], years)]
    g.write(g.OUT / "14-荒れやすいレースの確かめ-中央.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
