"""ばんえいの「隣どうしは続けて来やすい」を入れると、期待値で選ぶ買い方がどれだけ変わるか（入れない形との比べ）。

    uv run python "research/地方の4対象の予想/analysis/pools/c13_neighbor_effect.py" 14

同じ勝つ確率（市場だけ。c05）・同じ払戻の見込み（c02）で、当たる確率の計算だけを変える。レースごとに期待値の高い順の1点・3点を、全レースで買う。
購入を絞らないので、2つの形の点数は同じになる。差の幅は、開催日ごとの差のばらつきから出す。払戻は確定、返還になった組は選んだあとで外す。
出力: 隣どうしの効き-K<分>.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c07_value as value  # noqa: E402
import common  # noqa: E402
import pool_deck  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402

TICKETS, POINTS = ("枠連", "馬連", "馬単", "ワイド", "3連複", "3連単"), (1, 3)


def picked(table: pd.DataFrame, ev: np.ndarray, points: int) -> pd.DataFrame:
    """レースごとに期待値の高い順に points 点。"""
    order = np.lexsort((-ev, table["race"].to_numpy()))
    ranked = table.iloc[order]
    return ranked[(ranked.groupby("race").cumcount() < points).to_numpy() & ~ranked["refund"].to_numpy(bool)]


def main() -> None:
    common.lower_priority()
    minutes, rows = int(sys.argv[1]), []
    for target in (base.BANEI, base.SOUTH):
        deck, power = pool_deck.load(target, minutes), pool_order.powers()[target]
        market = value.grid_of(deck, pool_market.table(target, minutes), "p_market")
        far = {**power, "near_second": [0.0] * 3, "near_third": [0.0] * 3}
        for ticket in TICKETS:
            table = pd.read_parquet(pool_paths.DATA / f"payout-{target}-K{minutes}-{ticket}.parquet")
            table["race"] = pd.Index(deck.race_id).get_indexer(table["race_id"])
            table = table.sort_values("race", kind="stable").reset_index(drop=True)
            chances = {name: value.probability(ticket, table, market, deck, use) for name, use in (("入れる", power), ("入れない", far))}
            keep = chances["入れる"] >= value.LOWEST_P[ticket]
            for points in POINTS:
                days = {}
                for name, p in chances.items():
                    bets = picked(table[keep], (p * table["payout_hat"].to_numpy(float))[keep], points)
                    days[name] = bets.assign(date=deck.date[bets["race"].to_numpy()]).groupby("date")["payout"].agg(["sum", "size"])
                for period in ("作る", "選ぶ"):
                    first, end = base.PERIODS[target][period]
                    one, two = (days[name][(days[name].index >= first) & (days[name].index < end)] for name in ("入れる", "入れない"))
                    rate, other = one["sum"].sum() / one["size"].sum(), two["sum"].sum() / two["size"].sum()
                    gap = one["sum"] - rate * one["size"] - (two["sum"] - other * two["size"])
                    rows.append([target, minutes, ticket, points, period, int(one["size"].sum()), rate, other, rate - other, float(np.sqrt((gap ** 2).sum()) / one["size"].sum())])
        print(target, flush=True)
    out = pd.DataFrame(rows, columns=["対象", "分前", "券種", "点数/レース", "期間", "点数", "入れる", "入れない", "差", "差の標準誤差"])
    out.to_csv(pool_paths.REPORT / f"隣どうしの効き-K{minutes}.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
