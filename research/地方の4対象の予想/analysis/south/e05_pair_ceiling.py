"""枠単・枠連・馬単・馬連の上限: 確定オッズを全部知っていたとして、予想の組の確率 × 確定の組のオッズ が高い組を買うとどうなるか（実際には買えない）。

予想の確率は、確定の単勝の市場＋材料の先生（前の研究の5つの種の平均。年ごとに、それより前だけで学んだもの）。2022〜2026-03 の南関東。
比べ: 市場だけ（単勝の確率から作った組の確率）と、予想から作った組の確率。2着の割り振りの指数は 2022〜2023 年で決める。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import a21_softmax
import base
import common
import tickets

SPANS = {"22〜23年": ("2022-01-01", "2024-01-01"), "24年前半": ("2024-01-01", "2024-07-01"), "作る": setup.PERIODS["作る"], "選ぶ": setup.PERIODS["選ぶ"]}
KINDS = ("枠連", "枠単", "馬連", "馬単")
POWER = 0.85


def horses() -> pd.DataFrame:
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] == setup.TARGET) & (races["date"] >= "2022-01-01") & (races["date"] < base.FINAL_FROM)]
    table = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "frame_no", "race_date", "ran", "finish", "win_odds"], filters=[("year", ">=", 2022)])
    table = table[table["race_id"].isin(set(races["race_id"])) & table["ran"] & (table["win_odds"] > 0)]
    raw = pd.concat([pd.read_parquet(common.DATA / f"teacher-variants-{year}.parquet") for year in range(2022, 2027)])
    table = table.merge(raw, on=["race_id", "horse_no"]).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    inverse = 1.0 / table["win_odds"]
    table["m"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    raw_mean = table[[f"s{seed}" for seed in range(1, 6)]].mean(axis=1).to_numpy(float)
    table["p"] = a21_softmax.group_softmax(raw_mean + np.log(table["m"].to_numpy(float)), a21_softmax.race_starts(table["race_id"]))
    return table


def pairs(table: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for race, some in table.groupby("race_id", sort=False):
        out = {}
        for name in ("m", "p"):
            order = tickets.order_table(some[name].to_numpy(), POWER, POWER)
            out[name] = tickets.probabilities(order, some["horse_no"].to_numpy(), some["frame_no"].to_numpy(), KINDS)
        parts.append(out["m"].rename(columns={"p": "qm"}).assign(qp=out["p"]["p"].to_numpy(), race_id=race))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    common.lower_priority()
    path = setup.DATA / "pair-ceiling.parquet"
    table = horses()
    if not path.exists():
        found = pairs(table)
        joined = []
        paid = pd.read_parquet(base.DATA / "payouts.parquet")
        for kind in KINDS:
            part = found[found["ticket"] == kind]
            odds = pd.read_parquet(base.DATA / f"final-{kind}.parquet", filters=[("race_id", "in", list(set(part["race_id"])))])
            part = part.merge(odds[["race_id", "a", "b", "odds"]], on=["race_id", "a", "b"])
            part = part.merge(paid.loc[paid["ticket"] == kind, ["race_id", "a", "b", "payout"]], on=["race_id", "a", "b"], how="left")
            joined.append(part)
        pd.concat(joined, ignore_index=True).assign(paid=lambda t: t["payout"].fillna(0) / 100.0).to_parquet(path, index=False)
    out = pd.read_parquet(path).merge(table.drop_duplicates("race_id")[["race_id", "race_date"]], on="race_id")
    out["share"] = (1 / out["odds"]) / (1 / out["odds"]).groupby([out["race_id"], out["ticket"]]).transform("sum")
    for kind in KINDS:
        part = out[out["ticket"] == kind]
        won = part[part["paid"] > 0]
        print(f"\n== {kind}: 当たった組の対数尤度 " + " ".join(f"{name}[組の市場 {np.log(some['share']).mean():.4f}・単勝の市場から {np.log(some['qm']).mean():.4f}・予想から {np.log(some['qp']).mean():.4f}]"
              for name, (first, end) in SPANS.items() if len(some := won[(won["race_date"] >= first) & (won["race_date"] < end)])))
        for source in ("qm", "qp"):
            value = part[source] * part["odds"]
            for low, high in ((1.0, 1.1), (1.1, 1.2), (1.2, 1.4), (1.4, 1.7), (1.7, 2.5), (2.5, 99)):
                some = part[(value >= low) & (value < high) & (part[source] >= 0.01)]
                line = []
                for name, (first, end) in SPANS.items():
                    x = some.loc[(some["race_date"] >= first) & (some["race_date"] < end), "paid"]
                    line.append(f"{name} {x.mean() * 100:5.1f}%({len(x):5d}・除5 {(x.sum() - x.nlargest(5).sum()) / max(len(x), 1) * 100:4.0f})")
                print(f"  {'単勝の市場' if source == 'qm' else '予想      '} {low:.1f}〜{high:.1f}: " + " | ".join(line))


if __name__ == "__main__":
    sys.exit(main())
