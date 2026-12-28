"""上限の予想（確定オッズを知っていた場合）を、半年ごと・競馬場ごと・オッズの帯ごと・頭数ごと・期待値の帯ごとに数える。

    uv run python "research/地方の予想の作り直し/analysis/a37_ceiling_segments.py"

先に a36 を 2022〜2026 年ぶん流しておく（data/teacher-variants-<年>.parquet を読む）。予想は、乱数の種を変えた5つの平均。
- 買い方は単勝1点（勝つ確率 5% 以上で、期待値がいちばん高い馬）。期待値 = 勝つ確率 × 確定の単勝オッズ。
- 前の期間（2022〜2023 年）と後の期間（2024 年〜2026 年3月）を並べて、「前で良かった条件が、後でも良いか」を見る。
確定オッズは買う時刻には見えないので、実際に買える成績ではない（上限）。最後の評価の期間（2026-04〜）は読まない。
出力は reports/地方の予想の作り直し/37-上限を条件ごとに数える.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import common  # noqa: E402

SEEDS = ("s1", "s2", "s3", "s4", "s5")
YEARS = range(2022, 2027)
P_MIN = 0.05
LINES = (1.15, 1.25)
ODDS_EDGES = (1, 3, 5, 8, 12, 20, 40, 999)
FIELD_EDGES = (0, 8, 10, 12, 99)
EV_EDGES = (1.0, 1.1, 1.2, 1.35, 1.5, 2.0, 99)
SPANS = ("前（2022〜2023 年）", "後（2024 年〜2026 年3月）")


def picks() -> tuple[pd.DataFrame, pd.DataFrame]:
    """レースごとの軸（勝つ確率 5% 以上で期待値がいちばん高い馬）の表と、全部の馬の表。"""
    names = ["race_id", "horse_no", "race_date", "year", "venue", "win_odds", "win_payout", "f_field"]
    base = pd.read_parquet(common.FEATURES, columns=names, filters=[("year", ">=", YEARS[0])])
    base = base[base["race_date"] < common.TEST_FROM]
    raw = pd.concat([pd.read_parquet(common.DATA / f"teacher-variants-{year}.parquet") for year in YEARS])
    table = raw.merge(base, on=["race_id", "horse_no"]).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    inverse = 1.0 / table["win_odds"]
    market = np.log(inverse / inverse.groupby(table["race_id"]).transform("sum"))
    table["pw"] = a21_softmax.group_softmax(table[list(SEEDS)].mean(axis=1).to_numpy() + market.to_numpy(), a21_softmax.race_starts(table["race_id"]))
    table["ev"] = table["pw"] * table["win_odds"]
    table["span"] = np.where(table["year"] <= 2023, SPANS[0], SPANS[1])
    table["half"] = table["race_date"].str[:4] + " 年" + np.where(table["race_date"].str[5:7].astype(int) <= 6, "前半", "後半")
    pool = table[table["pw"] >= P_MIN]
    best = pool.loc[pool.groupby("race_id")["ev"].idxmax()].copy()
    best["paid"] = best["win_payout"].fillna(0) / 100.0
    return best, table


def cells(part: pd.DataFrame) -> list[str]:
    """点数・的中率・回収率・上位5件を除いた回収率（30 点に満たないときは点数だけ）。"""
    if len(part) < 30:
        return [f"{len(part):,}", "－", "－", "－"]
    rest = (part["paid"].sum() - part["paid"].nlargest(5).sum()) / (len(part) - 5)
    return [f"{len(part):,}", common.pct((part["paid"] > 0).mean()), common.pct(part["paid"].mean()), common.pct(rest)]


def both(part: pd.DataFrame) -> list[str]:
    return [cell for span in SPANS for cell in cells(part[part["span"] == span])]


def banded(chosen: pd.DataFrame, column: str, edges: tuple[float, ...], unit: str) -> list[list[str]]:
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        name = f"{low}{unit}以上" if high >= 99 else f"{low}〜{high}{unit}"
        rows.append([name, *both(chosen[(chosen[column] >= low) & (chosen[column] < high)])])
    return rows


def main() -> None:
    best, table = picks()
    head = [*[f"{span}の{what}" for span in SPANS for what in ("点数", "的中率", "回収率", "上位5件を除く")]]
    out = ["# 上限を条件ごとに数える（単勝・確定オッズが分かっていた場合）", "",
           "確定の市場の確率を出発点に材料を全部足した予想（乱数の種を変えた5つの平均）。単勝1点（勝つ確率 5% 以上で、期待値がいちばん高い馬）。",
           "**実際に買える成績ではない（上限）**。最後の評価の期間（2026-04〜）は含めていない。", ""]
    races = table.groupby("half")["race_id"].nunique()
    rows = []
    for half, part in best.groupby("half"):
        chosen = part.nlargest(int(races[half] * 0.20), "ev")
        rows.append([half, f"{chosen['ev'].min():.2f}", *cells(chosen)])
    out += ["## 半年ごと（その半年の中で、期待値の高い順に 20% のレース）", "", common.table(["半年", "期待値の線", "点数", "的中率", "回収率", "上位5件を除く"], rows), ""]
    out += ["## 期待値の帯ごと", "", common.table(["期待値", *head], banded(best, "ev", EV_EDGES, "")), ""]
    for line in LINES:
        chosen = best[best["ev"] >= line]
        rows = [[venue, *both(part)] for venue, part in chosen.groupby("venue")] + [["全体", *both(chosen)]]
        out += [f"## 競馬場ごと（期待値 {line} 以上）", "", common.table(["競馬場", *head], rows), ""]
    chosen = best[best["ev"] >= LINES[0]]
    out += [f"## 選んだ馬の確定オッズの帯ごと（期待値 {LINES[0]} 以上）", "", common.table(["確定オッズ", *head], banded(chosen, "win_odds", ODDS_EDGES, " 倍")), ""]
    out += [f"## 頭数ごと（期待値 {LINES[0]} 以上）", "", common.table(["頭数", *head], banded(chosen, "f_field", FIELD_EDGES, " 頭")), ""]
    (common.REPORTS / "37-上限を条件ごとに数える.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
