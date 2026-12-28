"""市場の偏りの調べ: 確定オッズの人気・中央馬か地方馬か・上位の形ごとに、9券種の回収率を年ごとに数える（予想は使わない。確定オッズなので、買い方の成績ではなく傾向の参考）。

「作る」（2020-01〜2024-06）で見つけた偏りが、「選ぶ」（2024-07〜2026-03）でも続くかを並べる。幅はレース単位の再抽出。
出力は graded/03-市場の偏り.md と graded/data/bias.csv。
"""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np
import pandas as pd

import g_common as g
from g_common import base, common

import money
import odds


def horses() -> pd.DataFrame:
    """走った馬の、確定の人気順・中央馬か・レースの形。"""
    table = pd.concat([odds.entries(base.GRADED, period).assign(period=period) for period in ("作る", "選ぶ")])
    table = table[table["final_win"] > 0].copy()
    table["jra"] = table["base_code"].isin(["1", "2"])
    table = table.sort_values(["race_id", "final_win", "horse_no"])
    table["rank"] = table.groupby("race_id").cumcount() + 1
    inverse = 1 / table["final_win"]
    table["share"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    return table


def shapes(table: pd.DataFrame) -> pd.Series:
    """レースの形: 断然（1番人気の単勝が 1.5 倍以下）・本命（1.6〜2.4 倍）・接近（2.5 倍以上）。"""
    first = table[table["rank"] == 1].set_index("race_id")["final_win"]
    return pd.Series(np.select([first <= 1.5, first < 2.5], ["断然", "本命"], "接近"), index=first.index)


def single_bets(table: pd.DataFrame) -> list[pd.DataFrame]:
    out = []
    for ticket in ("単勝", "複勝"):
        part = table[["race_id", "horse_no", "rank", "jra"]].rename(columns={"horse_no": "a"}).assign(ticket=ticket, b=0, c=0)
        for low, high, name in ((1, 1, "1番人気"), (2, 2, "2番人気"), (3, 3, "3番人気"), (4, 5, "4〜5番人気"), (6, 8, "6〜8番人気"), (9, 18, "9番人気〜")):
            for jra, side in ((True, "中央馬"), (False, "地方馬")):
                out.append(part[part["rank"].between(low, high) & (part["jra"] == jra)].assign(group=f"{ticket} {name} {side}"))
        out.append(part[~part["jra"]].sort_values("rank").drop_duplicates("race_id").assign(group=f"{ticket} 地方馬の中のいちばん人気"))
        out.append(part[part["jra"]].sort_values("rank", ascending=False).drop_duplicates("race_id").assign(group=f"{ticket} 中央馬の中のいちばん人気薄"))
    return out


def combo_bets(table: pd.DataFrame) -> list[pd.DataFrame]:
    """人気順の組（上位6頭の中）と、中央・地方の組み合わせごとの組。"""
    rows = []
    for race, part in table[table["rank"] <= 6].groupby("race_id"):
        no, jra = part["horse_no"].to_numpy(), part["jra"].to_numpy()
        for i, j in combinations(range(len(no)), 2):
            sides = "中央どうし" if jra[i] and jra[j] else "地方どうし" if not jra[i] and not jra[j] else "中央と地方"
            for ticket in ("馬連", "ワイド"):
                rows.append((race, ticket, no[i], no[j], 0, f"{ticket} {i + 1}-{j + 1}番人気", f"{ticket} 上位6頭の{sides}"))
        for i, j in permutations(range(min(4, len(no))), 2):
            rows.append((race, "馬単", no[i], no[j], 0, f"馬単 {i + 1}→{j + 1}番人気", ""))
        for i, j, k in combinations(range(len(no)), 3):
            count = int(jra[[i, j, k]].sum())
            rows.append((race, "3連複", no[i], no[j], no[k], f"3連複 {i + 1}-{j + 1}-{k + 1}番人気" if k < 5 else "", f"3連複 上位6頭の中央{count}頭"))
        for i, j, k in permutations(range(min(4, len(no))), 3):
            rows.append((race, "3連単", no[i], no[j], no[k], f"3連単 {i + 1}→{j + 1}→{k + 1}番人気", ""))
    table = pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "g1", "g2"])
    return [table[table[name] != ""].assign(group=lambda d, name=name: d[name]).drop(columns=["g1", "g2"]) for name in ("g1", "g2")]


def summary(bets: pd.DataFrame, info: pd.Series) -> pd.DataFrame:
    """組ごとに、作る・選ぶの点数・的中率・回収率・幅、年ごとに 100% を超えた年の数。"""
    rows = []
    for group, part in bets.groupby("group", sort=False):
        line = {"group": group}
        years = part.groupby(part["race_id"].str[:4])[["paid", "stake"]].sum()
        rate = years["paid"] / years["stake"]
        line["年ごと"] = "・".join(f"{value * 100:.0f}" for value in rate)
        for period in ("作る", "選ぶ"):
            some = part[part["race_id"].map(info) == period].groupby("race_id")[["paid", "stake"]].sum()
            count = part[part["race_id"].map(info) == period]
            low, high = g.boot_rate(some["paid"].to_numpy(), some["stake"].to_numpy(), 2000) if len(some) else (np.nan, np.nan)
            line.update({f"{period}点": len(count), f"{period}的中": (count["paid"] > 0).mean(), f"{period}回収": some["paid"].sum() / max(some["stake"].sum(), 1), f"{period}下": low, f"{period}上": high})
        rows.append(line)
    return pd.DataFrame(rows)


def show(table: pd.DataFrame) -> str:
    rows = [[row.group, row.作る点, common.pct(row.作る的中), common.pct(row.作る回収), f"{row.作る下 * 100:.0f}〜{row.作る上 * 100:.0f}", row.選ぶ点, common.pct(row.選ぶ的中), common.pct(row.選ぶ回収), f"{row.選ぶ下 * 100:.0f}〜{row.選ぶ上 * 100:.0f}", row.年ごと]
            for row in table.itertuples()]
    return common.table(["組", "作る 点", "的中", "回収率", "幅", "選ぶ 点", "的中", "回収率", "幅", "年ごと（2020〜2026）"], rows)


def main() -> None:
    common.lower_priority()
    table, book = horses(), money.Book.read()
    info = table.drop_duplicates("race_id").set_index("race_id")["period"]
    form = shapes(table)
    sold = book.sold[book.sold["sold"] == 1]
    on_sale = set(zip(sold["race_id"], sold["ticket"]))
    bets = pd.concat([*single_bets(table), *combo_bets(table)], ignore_index=True).assign(stake=100)
    bets = bets[[key in on_sale for key in zip(bets["race_id"], bets["ticket"])]]
    parts = [money.settle(part, book) for _, part in bets.groupby("group", sort=False)]          # 組ごとに精算（同じ組番が別の組にも出るため）
    settled = pd.concat(parts, ignore_index=True)
    whole = summary(settled, info)
    formed = settled[settled["group"].isin(["単勝 1番人気 中央馬", "単勝 2番人気 中央馬", "複勝 1番人気 中央馬", "複勝 2番人気 中央馬", "馬連 1-2番人気", "馬単 1→2番人気", "馬単 2→1番人気", "ワイド 1-2番人気", "3連複 1-2-3番人気", "3連単 1→2→3番人気"])].copy()
    formed["group"] = formed["race_id"].map(form) + "｜" + formed["group"]
    shaped = summary(formed, info).sort_values("group")
    counts = pd.crosstab(form, form.index.map(info))
    first = table[table["rank"] == 1]
    order = settled[settled["group"].str.match("^(単勝|複勝)")]
    lines = ["# 市場の偏り（確定オッズの人気で分けた参考。買い方の成績ではない）", "", "## レースの形（1番人気の単勝: 断然 1.5倍以下・本命 1.6〜2.4倍・接近 2.5倍以上）", "", common.table(["形", *counts.columns], [[name, *row] for name, row in zip(counts.index, counts.to_numpy())]), "",
             f"- 1番人気が地方馬: {int((~first['jra']).sum())} / {len(first)} レース", "", "## 単勝・複勝", "", show(whole[whole["group"].isin(order["group"].unique())]), "", "## 組（上位の人気どうし）", "",
             show(whole[~whole["group"].isin(order["group"].unique())]), "", "## 形ごと", "", show(shaped)]
    g.write(g.OUT / "03-市場の偏り.md", lines)
    pd.concat([whole.assign(表="全体"), shaped.assign(表="形")]).to_csv(g.DATA / "bias.csv", index=False, encoding="utf-8-sig")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
