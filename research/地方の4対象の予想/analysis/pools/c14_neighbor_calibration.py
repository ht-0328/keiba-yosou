"""馬番の近さを入れた確率は、隣どうしの組で実際と合っているか（確率の帯ごと。当たり ÷ 確率の合計。1 なら合っている）。

    uv run python "research/地方の4対象の予想/analysis/pools/c14_neighbor_calibration.py" 14

勝つ確率は市場だけ（c05）。入れる・入れないの2つを並べる。選ぶ期間も別に出す。出力: 隣どうしの確率の合い方-K<分>.csv。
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
import c12_neighbor_bets as near_bets  # noqa: E402
import common  # noqa: E402
import pool_deck  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402

BANDS = [0, 0.003, 0.01, 0.03, 0.1, 1.01]


def main() -> None:
    common.lower_priority()
    minutes, parts = int(sys.argv[1]), []
    for target in (base.BANEI, base.SOUTH):
        deck, power = pool_deck.load(target, minutes), pool_order.powers()[target]
        market = value.grid_of(deck, pool_market.table(target, minutes), "p_market")
        far = {**power, "near_second": [0.0] * 3, "near_third": [0.0] * 3}
        for ticket in ("馬連", "ワイド", "3連複"):
            table = pd.read_parquet(pool_paths.DATA / f"payout-{target}-K{minutes}-{ticket}.parquet")
            table["race"] = pd.Index(deck.race_id).get_indexer(table["race_id"])
            table = table.sort_values("race", kind="stable").reset_index(drop=True)
            with_near, without = (value.probability(ticket, table, market, deck, use) for use in (power, far))
            keep = ~table["refund"].to_numpy(bool)
            frame = pd.DataFrame({"対象": target, "券種": ticket, "期間": [base.period_of(target, date) for date in deck.date[table["race"]]], "隣どうしの数": near_bets.neighbors(table, ticket),
                                  "帯": pd.cut(without, BANDS).astype(str), "組": 1, "当たり": (table["payout"] > 0).astype(int), "入れる": with_near, "入れない": without})[keep]
            parts.append(frame.groupby(["対象", "券種", "隣どうしの数", "帯", "期間"], as_index=False).sum())
    out = pd.concat(parts)
    for name in ("入れる", "入れない"):
        out[f"比（{name}）"] = out["当たり"] / out[name]
    out["誤差"] = np.sqrt(out["当たり"]) / out["入れる"]
    out.to_csv(pool_paths.REPORT / f"隣どうしの確率の合い方-K{minutes}.csv", index=False, encoding="utf-8-sig")
    whole = out.groupby(["対象", "券種", "隣どうしの数", "帯"])[["組", "当たり", "入れる", "入れない"]].sum()
    whole["比（入れる）"], whole["比（入れない）"], whole["誤差"] = whole["当たり"] / whole["入れる"], whole["当たり"] / whole["入れない"], np.sqrt(whole["当たり"]) / whole["入れる"]
    print(whole.round(3).to_string())


if __name__ == "__main__":
    main()
