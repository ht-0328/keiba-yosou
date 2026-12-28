"""買い方の形の比べ（その2）: 点数の上限・当たる確率の下限・賭け金の割り方・レースごとに券種を1つ選ぶ・単勝の期待値の高い馬を軸にする・日ごとの上限。

    python e11_plans2.py [先生の形]
どれも「単勝・枠連・枠単のうち期待値 1.10 以上を全部・当たる確率に比例」を出発点に、1か所だけ変える。14 分前と 12 分前の両方で数える。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import bench
import common
import compare
import plans
import terms

LINE = 1.10
BASE = plans.Form("基準", compare.KINDS, ev=LINE)


def weighted(pool: pd.DataFrame, weight: pd.Series) -> pd.DataFrame:
    """賭け金の重みを付け、レースごとの成績（1行1レース）にする。"""
    out = pool.assign(w=weight / weight.groupby(pool["race_id"]).transform("sum"))
    out["score"] = (out["w"] * (out["ev"] - 1)).groupby(out["race_id"]).transform("sum")
    return plans.by_race(out)


def good(table: pd.DataFrame, line: float = LINE, p_min: float = plans.P_FLOOR) -> pd.DataFrame:
    pool = table[(table["ev"] >= line) & (table["p"] >= p_min)]
    return pool.assign(gain=pool["p"] * (pool["ev"] - 1))


def one_ticket(pool: pd.DataFrame) -> pd.DataFrame:
    """レースごとに、期待の利益の合計がいちばん大きい券種だけ。"""
    total = pool.groupby(["race_id", "ticket"])["gain"].sum().reset_index()
    best = total.loc[total.groupby("race_id")["gain"].idxmax(), ["race_id", "ticket"]]
    return pool.merge(best, on=["race_id", "ticket"])


def axis(table: pd.DataFrame, frames: pd.DataFrame, line: float) -> pd.DataFrame:
    """単勝の期待値がいちばん高い馬（線以上・勝つ確率 5% 以上）を軸にして、その馬の枠が1着の枠単と、その枠を含む枠連（期待値 1.0 以上）と、その単勝。"""
    single = table[(table["ticket"] == "単勝") & (table["p"] >= 0.05) & (table["ev"] >= line)]
    head = single.loc[single.groupby("race_id")["ev"].idxmax(), ["race_id", "a"]].rename(columns={"a": "horse_no"}).merge(frames, on=["race_id", "horse_no"])
    pool = table[(table["ev"] >= 1.0) & (table["p"] >= plans.P_FLOOR)].merge(head, on="race_id")
    keep = ((pool["ticket"] == "単勝") & (pool["a"] == pool["horse_no"])) | ((pool["ticket"] == "枠単") & (pool["a"] == pool["frame"])) | ((pool["ticket"] == "枠連") & ((pool["a"] == pool["frame"]) | (pool["b"] == pool["frame"])))
    return pool[keep]


def forms(table: pd.DataFrame, frames: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pool = good(table)
    out = {"基準（期待値1.10以上を全部）": weighted(pool, pool["p"])}
    order = pool.sort_values(["race_id", "gain"], ascending=[True, False])
    place = order.groupby("race_id").cumcount()
    for points in (1, 2, 3, 5, 8):
        out[f"期待の利益の大きい順に{points}点まで"] = weighted(order[place < points], order["p"][place < points])
    for p_min in (0.02, 0.03, 0.05, 0.10):
        some = good(table, p_min=p_min)
        out[f"当たる確率{p_min:.0%}以上だけ"] = weighted(some, some["p"])
    out["賭け金: 均等"] = weighted(pool, pd.Series(1.0, index=pool.index))
    out["賭け金: 期待の利益に比例"] = weighted(pool, pool["gain"])
    out["賭け金: ケリーの形（(期待値−1)÷(オッズ−1)）"] = weighted(pool, (pool["ev"] - 1) / (pool["pay"] - 1).clip(lower=0.5))
    single = one_ticket(pool)
    out["レースごとに券種を1つ選ぶ"] = weighted(single, single["p"])
    for line in (1.0, 1.1, 1.2):
        some = axis(table, frames, line)
        out[f"単勝の期待値{line:.1f}以上の馬を軸に枠連・枠単・単勝"] = weighted(some, some["p"])
        pairs = some[some["ticket"] != "単勝"]
        out[f"単勝の期待値{line:.1f}以上の馬を軸に枠連・枠単"] = weighted(pairs, pairs["p"])
    for low, high in ((1.1, 1.3), (1.1, 1.5), (1.2, 9), (1.3, 9), (1.5, 9)):
        some = pool[(pool["ev"] >= low) & (pool["ev"] < high)]
        out[f"期待値{low:.1f}〜{high:.1f}の組だけ"] = weighted(some, some["p"])
    return out


def main() -> None:
    common.lower_priority()
    form = sys.argv[1] if len(sys.argv) > 1 else "all+south"
    entries = pd.read_parquet(setup.base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame"]).drop_duplicates(["race_id", "horse_no"])
    found = {}
    for offset in (14, 12):
        for title, races in forms(pd.read_parquet(terms.path(offset, form)), entries).items():
            bench.record("買い方の形（その2）", f"{form} K{offset} {title}", races.rename(columns={"ret": "paid"}), "1か所だけ変えた比べ")
            found.setdefault(title, []).append(plans.stats(races))
    rows = []
    for title, pair in found.items():
        cells = [f"{stats[name]['回収率'] * 100:.0f}（{stats[name]['除5'] * 100:.0f}・{stats[name]['購入率']:.0%}・{stats[name]['点数']:.1f}点・的中{stats[name]['的中']:.0%}）" for stats in pair for name in setup.PERIODS]
        halves = [" ".join(f"{stats[name]['回収率'] * 100:.0f}" if np.isfinite(stats[name]["回収率"]) else "－" for name in setup.HALVES) for stats in pair]
        rows.append([title, *cells, *halves])
    text = common.table(["形", "14分前 作る", "14分前 選ぶ", "12分前 作る", "12分前 選ぶ", "14分前 半年ごと", "12分前 半年ごと"], rows)
    (setup.OUT / "09-買い方の形の比べ.md").write_text(f"# 買い方の形の比べ（予想は {form}）\n\n欄は「回収率（上位5件を除いた回収率・購入率・平均点数・レースの的中率）」。\n\n" + text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
