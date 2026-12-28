"""枠連・枠単・馬連・馬単（と単勝）の買い方の比べ: 期待値の高い組を、レースごとに何点まで・どの線で買うか。

線は「作る」で購入率（買うレースの割合）が決めた値になるように決めて、「選ぶ」にそのまま当てる。1点 100 円・確定の払戻。
    python e07_pairs.py 10
"""

from __future__ import annotations

import sys

import pandas as pd
import setup

import bench
import common
import pair_value

FORMS = {"枠連": ("枠連",), "枠単": ("枠単",), "枠連＋枠単": ("枠連", "枠単"), "馬連": ("馬連",), "馬単": ("馬単",)}
RATES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def pick(table: pd.DataFrame, kinds: tuple[str, ...], points: int) -> pd.DataFrame:
    """レースごとに、期待値の高い順に ``points`` 点。"""
    pool = table[table["ticket"].isin(kinds) & (table["qp"] >= pair_value.P_FLOOR) & table["ev"].notna()]
    order = pool.sort_values(["race_id", "ev"], ascending=[True, False])
    return order[order.groupby("race_id").cumcount() < points]


def race_line(chosen: pd.DataFrame, rate: float) -> float:
    """「作る」で、買うレースの割合が ``rate`` になる期待値の線（レースの中の最大で数える）。"""
    first, end = setup.PERIODS["作る"]
    top = chosen[(chosen["race_date"] >= first) & (chosen["race_date"] < end)].groupby("race_id")["ev"].max()
    total = int(bench.races()["date"].between(first, end, inclusive="left").sum())
    return float(top.nlargest(max(1, int(round(total * rate)))).min())


def line(chosen: pd.DataFrame) -> str:
    dates, out = bench.races()["date"], []
    for name, (first, end) in setup.PERIODS.items():
        part = chosen[(chosen["race_date"] >= first) & (chosen["race_date"] < end)]
        races, total = part["race_id"].nunique(), int(dates.between(first, end, inclusive="left").sum())
        low, high = bench.width(chosen, name)
        hit = (part.groupby("race_id")["paid"].max() > 0).mean()
        out.append(f"{name} {races / total:4.0%}・{len(part) / max(races, 1):.1f}点・的中{hit:4.0%}・{part['paid'].mean() * 100:5.1f}%（{low * 100:.0f}〜{high * 100:.0f}・除5 {(part['paid'].sum() - part['paid'].nlargest(5).sum()) / len(part) * 100:.0f}）")
    halves = bench.spans(chosen, setup.HALVES)
    return " | ".join(out) + " | " + " ".join(f"{stats['回収率'] * 100:.0f}" for stats in halves.values())


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1])
    table = pair_value.values(pd.read_parquet(setup.DATA / f"pairs-K{offset}.parquet"))
    for name, kinds in FORMS.items():
        for points in (1, 2, 3, 5):
            chosen = pick(table, kinds, points)
            print(f"\n== K{offset} {name}・{points} 点まで")
            for rate in RATES:
                limit = race_line(chosen, rate)
                bought = chosen[chosen["ev"] >= limit]
                bench.record("組の券種", f"K{offset} {name} {points}点まで {rate:.0%}", bought, f"期待値 {limit:.3f} 以上の組だけ。購入率の欄は点数÷レース")
                print(f"{rate:4.0%} 線{limit:.2f} {line(bought)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
